package com.brill.autototp.extractor

import kotlin.math.exp

/**
 * Pluggable Stage 2 candidate scorer.
 * Baseline uses HeuristicCandidateScorer; Phase 2 plugs in MlCandidateScorer (ONNX/TFLite)
 * consuming CandidateFeatures.toFloatArray() without changing any upstream/downstream code.
 */
interface CandidateScorer {
    val threshold: Float
    fun score(input: MessageInput, candidate: OtpCandidate): Float
}

/**
 * Multilingual (ZH/EN/JA) linear/logistic heuristic scorer over CandidateFeatures.
 * Produces calibrated probability in [0, 1].
 */
class HeuristicCandidateScorer(
    override val threshold: Float = 0.62f
) : CandidateScorer {

    override fun score(input: MessageInput, candidate: OtpCandidate): Float {
        val f = candidate.features

        // Hard vetoes for high-confidence non-OTP patterns
        if (f.looksLikeHotline) return 0.01f
        if (f.hasNegativePrefix) return 0.02f
        if (f.hasNegativeSuffix) return 0.02f
        if (f.hasPromoOrDeliveryOnly && !f.hasReplyConfirmCue) return 0.02f

        // Mixed alphanumeric / all-letter codes MUST have close OTP context to avoid product/order/ID/promo false positives
        val hasCloseAlphaOtpContext = f.hasStrongKeywordLeft ||
            f.hasStrongKeywordRight ||
            (f.hasStrongKeywordGlobal && f.nearestStrongKeywordDist <= 28 && (f.hasColonBefore || f.hasSupportingOtpCue))
        if (f.hasMixedAlphaNum && !hasCloseAlphaOtpContext) {
            return 0.05f
        }
        if (f.hasNegativeMessageContext && f.hasMixedAlphaNum && !f.hasSupportingOtpCue) {
            return 0.03f
        }

        // Pure year numbers (e.g., 2026) need explicit immediately adjacent OTP keyword
        if (f.looksLikeYear && !f.hasStrongKeywordLeft && !f.hasStrongKeywordRight) {
            return 0.03f
        }

        // Start with negative bias: require positive OTP evidence
        var logit = -2.2f

        // Strong keyword proximity
        if (f.hasStrongKeywordLeft) logit += 2.9f
        if (f.hasStrongKeywordRight) logit += 2.1f
        if (f.hasStrongKeywordGlobal) {
            logit += when {
                f.nearestStrongKeywordDist <= 6 -> 1.8f
                f.nearestStrongKeywordDist <= 18 -> 1.2f
                f.nearestStrongKeywordDist <= 45 -> 0.6f
                else -> 0.1f
            }
        }

        // Supporting security/expiry cues
        if (f.hasSupportingOtpCue) logit += 1.0f
        if (f.hasReplyConfirmCue) logit += 3.2f

        // Token shape priors
        if (f.hasGPrefix) logit += 3.5f
        if (f.isSixDigits) logit += 1.2f
        else if (f.isFourDigits) logit += 0.6f
        else if (f.isAllDigits && f.length in 5..8) logit += 0.5f

        if (f.isSplitSixDigit) {
            logit += if (f.hasStrongKeywordGlobal || f.hasSupportingOtpCue) 1.0f else -1.5f
        }

        if (f.hasMixedAlphaNum) {
            logit += if (f.length == 6) 0.4f else -0.4f
        }

        // Formatting cues
        if (f.hasColonBefore) logit += 0.7f
        if (f.hasBracketAround && (f.hasStrongKeywordGlobal || f.hasReplyConfirmCue)) logit += 0.8f

        // Penalties
        if (f.looksLikeYear) logit -= 1.2f
        if (f.hasNegativeMessageContext && !f.hasStrongKeywordLeft && !f.hasReplyConfirmCue) {
            logit -= 2.0f
        }

        // Slight tie-breaker preferring earlier tokens when multiple numbers exist in an OTP message
        logit += (1f - f.relativePosition) * 0.25f

        return sigmoid(logit)
    }

    private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
}
