package com.brill.autototp.extractor

data class MessageInput(
    val packageName: String,
    val title: String = "",
    val text: String = "",
    val bigText: String = "",
    val sender: String = "",
    val timestampMs: Long = System.currentTimeMillis()
) {
    /**
     * Combine non-duplicate segments into a single canonical string for extraction.
     */
    fun combinedText(): String {
        val parts = LinkedHashSet<String>()
        if (title.isNotBlank()) parts.add(title.trim())
        if (bigText.isNotBlank()) {
            parts.add(bigText.trim())
        } else if (text.isNotBlank()) {
            parts.add(text.trim())
        } else if (text.isNotBlank() && !bigText.contains(text.trim())) {
            parts.add(text.trim())
        }
        if (bigText.isNotBlank() && text.isNotBlank() && !bigText.contains(text.trim())) {
            parts.add(text.trim())
        }
        return parts.joinToString("\n")
    }

    val isEmailSource: Boolean
        get() = packageName == "com.google.android.gm" || packageName.contains("mail", ignoreCase = true)

    val isSmsSource: Boolean
        get() = packageName == "com.google.android.apps.messaging" || packageName.contains("mms", ignoreCase = true)
}

/**
 * Fixed-schema numeric feature vector for a single candidate token.
 * Shared between HeuristicCandidateScorer (baseline) and future MlCandidateScorer (ONNX/TFLite).
 */
data class CandidateFeatures(
    val length: Int,
    val isAllDigits: Boolean,
    val isSixDigits: Boolean,
    val isFourDigits: Boolean,
    val hasMixedAlphaNum: Boolean,
    val isSplitSixDigit: Boolean,
    val hasGPrefix: Boolean,
    val looksLikeYear: Boolean,
    val looksLikeHotline: Boolean,
    val hasStrongKeywordLeft: Boolean,
    val hasStrongKeywordRight: Boolean,
    val hasStrongKeywordGlobal: Boolean,
    val nearestStrongKeywordDist: Int,
    val hasSupportingOtpCue: Boolean,
    val hasReplyConfirmCue: Boolean,
    val hasBracketAround: Boolean,
    val hasColonBefore: Boolean,
    val hasNegativePrefix: Boolean,
    val hasNegativeSuffix: Boolean,
    val hasNegativeMessageContext: Boolean,
    val hasPromoOrDeliveryOnly: Boolean,
    val isEmailSource: Boolean,
    val isSmsSource: Boolean,
    val relativePosition: Float
) {
    fun toFloatArray(): FloatArray = floatArrayOf(
        length.toFloat(),
        if (isAllDigits) 1f else 0f,
        if (isSixDigits) 1f else 0f,
        if (isFourDigits) 1f else 0f,
        if (hasMixedAlphaNum) 1f else 0f,
        if (isSplitSixDigit) 1f else 0f,
        if (hasGPrefix) 1f else 0f,
        if (looksLikeYear) 1f else 0f,
        if (looksLikeHotline) 1f else 0f,
        if (hasStrongKeywordLeft) 1f else 0f,
        if (hasStrongKeywordRight) 1f else 0f,
        if (hasStrongKeywordGlobal) 1f else 0f,
        nearestStrongKeywordDist.coerceAtMost(200).toFloat() / 200f,
        if (hasSupportingOtpCue) 1f else 0f,
        if (hasReplyConfirmCue) 1f else 0f,
        if (hasBracketAround) 1f else 0f,
        if (hasColonBefore) 1f else 0f,
        if (hasNegativePrefix) 1f else 0f,
        if (hasNegativeSuffix) 1f else 0f,
        if (hasNegativeMessageContext) 1f else 0f,
        if (hasPromoOrDeliveryOnly) 1f else 0f,
        if (isEmailSource) 1f else 0f,
        if (isSmsSource) 1f else 0f,
        relativePosition
    )
}

data class OtpCandidate(
    val code: String,
    val rawToken: String,
    val startIndex: Int,
    val endIndex: Int,
    val features: CandidateFeatures
)

data class OtpResult(
    val code: String,
    val confidence: Float,
    val packageName: String,
    val senderLabel: String,
    val snippet: String
)
