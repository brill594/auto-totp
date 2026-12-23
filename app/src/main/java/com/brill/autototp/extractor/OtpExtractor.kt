package com.brill.autototp.extractor

class OtpExtractor(
    private val generator: CandidateGenerator = CandidateGenerator(),
    private val scorer: CandidateScorer = HeuristicCandidateScorer()
) {
    fun extract(input: MessageInput): OtpResult? {
        val candidates = generator.generate(input)
        if (candidates.isEmpty()) return null

        var bestCandidate: OtpCandidate? = null
        var bestScore = -1f

        for (candidate in candidates) {
            val s = scorer.score(input, candidate)
            if (s > bestScore) {
                bestScore = s
                bestCandidate = candidate
            }
        }

        val winner = bestCandidate ?: return null
        if (bestScore < scorer.threshold) return null

        val combined = input.combinedText()
        val sender = resolveSender(input, combined)
        return OtpResult(
            code = winner.code,
            confidence = bestScore,
            packageName = input.packageName,
            senderLabel = sender,
            snippet = combined.replace('\n', ' ').take(80)
        )
    }

    private fun resolveSender(input: MessageInput, combined: String): String {
        // Extract Chinese signature like 【招商银行】 or [GitHub]
        val bracketMatch = Regex("""^[【\[]([^】\]]{2,16})[】\]]""").find(combined.trim())
            ?: Regex("""[【\[]([^】\]]{2,16})[】\]]$""").find(combined.trim())
        if (bracketMatch != null) {
            return bracketMatch.groupValues[1].trim()
        }
        if (input.sender.isNotBlank()) return input.sender.trim().take(20)
        if (input.title.isNotBlank()) return input.title.trim().take(20)
        return when {
            input.isEmailSource -> "Gmail"
            input.isSmsSource -> "短信"
            else -> input.packageName.substringAfterLast('.')
        }
    }
}
