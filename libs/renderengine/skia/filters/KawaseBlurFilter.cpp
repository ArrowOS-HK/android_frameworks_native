/*
 * Copyright 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "KawaseBlurFilter.h"
#include <SkCanvas.h>
#include <SkData.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <log/log.h>
#include <utils/Trace.h>

namespace android {
namespace renderengine {
namespace skia {

KawaseBlurFilter::KawaseBlurFilter(): BlurFilter() {
    // 5-tap Dual-Kawase downsample shader (center weight 4, corners weight 1 each -> / 8)
    SkString downsampleString(R"(
        uniform shader child;
        uniform float in_blurOffset;

        half4 main(float2 xy) {
            half4 sum = child.eval(xy) * 4.0;
            sum += child.eval(xy - float2(in_blurOffset, in_blurOffset));
            sum += child.eval(xy + float2(in_blurOffset, in_blurOffset));
            sum += child.eval(xy + float2(in_blurOffset, -in_blurOffset));
            sum += child.eval(xy - float2(in_blurOffset, -in_blurOffset));
            return half4(sum.rgb * 0.125, 1.0);
        }
    )");

    // 8-tap Dual-Kawase tent upsample shader + subtle ColorOS vibrancy & triangular dither
    SkString upsampleString(R"(
        uniform shader child;
        uniform float in_blurOffset;
        uniform float in_vibrancy;
        uniform float in_dither;

        float triDither(float2 xy) {
            float r1 = fract(sin(dot(xy, float2(12.9898, 78.233))) * 43758.5453);
            float r2 = fract(sin(dot(xy + 1.37, float2(39.346, 11.135))) * 24634.6345);
            return (r1 + r2 - 1.0) / 255.0;
        }

        half4 main(float2 xy) {
            float2 h = float2(in_blurOffset, in_blurOffset);
            float2 f = h * 2.0;

            half4 sum = child.eval(xy + float2(-f.x, 0.0));
            sum += child.eval(xy + float2(-h.x, h.y)) * 2.0;
            sum += child.eval(xy + float2(0.0, f.y));
            sum += child.eval(xy + float2(h.x, h.y)) * 2.0;
            sum += child.eval(xy + float2(f.x, 0.0));
            sum += child.eval(xy + float2(h.x, -h.y)) * 2.0;
            sum += child.eval(xy + float2(0.0, -f.y));
            sum += child.eval(xy + float2(-h.x, -h.y)) * 2.0;
            half3 rgb = sum.rgb * (1.0 / 12.0);

            if (in_vibrancy > 0.001) {
                half luma = dot(rgb, half3(0.2126, 0.7152, 0.0722));
                rgb = clamp(mix(half3(luma), rgb, half(1.0 + in_vibrancy)),
                            half3(0.0), half3(1.0));
            }
            if (in_dither > 0.5) {
                rgb = clamp(rgb + half(triDither(xy)), half3(0.0), half3(1.0));
            }
            return half4(rgb, 1.0);
        }
    )");

    auto [blurEffect, error] = SkRuntimeEffect::MakeForShader(downsampleString);
    if (!blurEffect) {
        LOG_ALWAYS_FATAL("RuntimeShader downsample error: %s", error.c_str());
    }
    mBlurEffect = std::move(blurEffect);

    auto [upsampleEffect, upError] = SkRuntimeEffect::MakeForShader(upsampleString);
    if (!upsampleEffect) {
        LOG_ALWAYS_FATAL("RuntimeShader upsample error: %s", upError.c_str());
    }
    mUpsampleEffect = std::move(upsampleEffect);
}

sk_sp<SkImage> KawaseBlurFilter::generate(GrRecordingContext* context, const uint32_t blurRadius,
                                          const sk_sp<SkImage> input, const SkRect& blurRect)
    const {
    // Base output surface matches kInputScale (0.25x) expected by BlurFilter::drawBlurRegion.
    const int baseW = std::max(1, static_cast<int>(std::ceil(blurRect.width() * kInputScale)));
    const int baseH = std::max(1, static_cast<int>(std::ceil(blurRect.height() * kInputScale)));
    const SkImageInfo baseInfo = input->imageInfo().makeWH(baseW, baseH);

    SkMatrix blurMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
    blurMatrix.postScale(static_cast<float>(baseW) / std::max(1.0f, blurRect.width()),
                         static_cast<float>(baseH) / std::max(1.0f, blurRect.height()));

    // Smoothly map blurRadius into pyramid depth (0..3 mip levels below 1/4 scale) and sub-texel offset.
    const float radiusNorm = std::max(1.0f, static_cast<float>(blurRadius)) / 12.0f;
    const float logDepth = radiusNorm > 1.0f ? std::min(static_cast<float>(kMaxPasses), std::log2(radiusNorm)) : 0.0f;
    const uint32_t mipLevels = static_cast<uint32_t>(std::ceil(logDepth));
    const float lastLevelFrac = mipLevels > 0 ? (logDepth - static_cast<float>(mipLevels - 1)) : radiusNorm;
    const float baseOffset = mipLevels > 0
            ? 0.55f
            : std::clamp(0.25f + 0.55f * radiusNorm, 0.25f, 0.85f);

    SkSamplingOptions linear(SkFilterMode::kLinear, SkMipmapMode::kNone);
    SkRuntimeShaderBuilder downBuilder(mBlurEffect);
    downBuilder.child("child") =
            input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, blurMatrix);
    downBuilder.uniform("in_blurOffset") = baseOffset;

    sk_sp<SkImage> current = downBuilder.makeImage(context, nullptr, baseInfo, false);
    if (!current || mipLevels == 0) {
        if (!current) return current;
        // Apply light vibrancy + dither even for small radii in single pass.
        SkRuntimeShaderBuilder finalBuilder(mUpsampleEffect);
        finalBuilder.child("child") =
                current->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear);
        finalBuilder.uniform("in_blurOffset") = std::clamp(0.35f * radiusNorm, 0.20f, 0.55f);
        finalBuilder.uniform("in_vibrancy") = 0.14f;
        finalBuilder.uniform("in_dither") = 1.0f;
        return finalBuilder.makeImage(context, nullptr, baseInfo, false);
    }

    // Dual-Kawase downsample pyramid (each step halves dimensions, zero sparse grid artifacts).
    std::vector<SkImageInfo> infos;
    infos.reserve(mipLevels + 1);
    infos.push_back(baseInfo);

    for (uint32_t i = 0; i < mipLevels; ++i) {
        const SkImageInfo& prevInfo = infos.back();
        const int nextW = std::max(4, (prevInfo.width() + 1) / 2);
        const int nextH = std::max(4, (prevInfo.height() + 1) / 2);
        const SkImageInfo nextInfo = prevInfo.makeWH(nextW, nextH);

        const float offset = (i + 1 == mipLevels)
                ? std::clamp(0.50f + 0.45f * lastLevelFrac, 0.45f, 0.95f)
                : 0.75f;
        const SkMatrix downMat = SkMatrix::Scale(
                static_cast<float>(nextW) / prevInfo.width(),
                static_cast<float>(nextH) / prevInfo.height());

        downBuilder.child("child") =
                current->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, downMat);
        downBuilder.uniform("in_blurOffset") = offset;
        sk_sp<SkImage> nextImg = downBuilder.makeImage(context, nullptr, nextInfo, false);
        if (!nextImg) break;
        current = std::move(nextImg);
        infos.push_back(nextInfo);
    }

    // Dual-Kawase 8-tap tent upsample chain back to kInputScale baseInfo.
    SkRuntimeShaderBuilder upBuilder(mUpsampleEffect);
    for (size_t idx = infos.size() - 1; idx > 0; --idx) {
        const SkImageInfo& srcInfo = infos[idx];
        const SkImageInfo& dstInfo = infos[idx - 1];
        const bool isFinalPass = (idx == 1);
        const float offset = (idx == infos.size() - 1)
                ? std::clamp(0.65f + 0.55f * lastLevelFrac, 0.65f, 1.20f)
                : 0.90f;
        const SkMatrix upMat = SkMatrix::Scale(
                static_cast<float>(dstInfo.width()) / srcInfo.width(),
                static_cast<float>(dstInfo.height()) / srcInfo.height());

        upBuilder.child("child") =
                current->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linear, upMat);
        upBuilder.uniform("in_blurOffset") = offset;
        upBuilder.uniform("in_vibrancy") = isFinalPass ? 0.16f : 0.0f;
        upBuilder.uniform("in_dither") = isFinalPass ? 1.0f : 0.0f;
        sk_sp<SkImage> nextImg = upBuilder.makeImage(context, nullptr, dstInfo, false);
        if (!nextImg) break;
        current = std::move(nextImg);
    }

    return current;
}

} // namespace skia
} // namespace renderengine
} // namespace android
