package com.brill.autototp.extractor

import android.content.Context
import java.io.InputStream
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin Stage-2 offline ML candidate scorer executing the exported TinyMLP JSON model
 * (`assets/otp_scorer_model.json`, schema `v1_24f`, 24 -> 24 (ReLU) -> 1 (Sigmoid)).
 *
 * Uses a self-contained pure-Kotlin JSON parser (no `org.json` / native `.so` dependencies) so
 * JVM unit tests and Android runtime execute identical 64-bit floating-point math.
 */
class MlCandidateScorer private constructor(
    val schemaVersion: String,
    val modelType: String,
    override val threshold: Float,
    val hiddenDim: Int,
    private val mean: DoubleArray,
    private val std: DoubleArray,
    private val w1: Array<DoubleArray>,
    private val b1: DoubleArray,
    private val w2: DoubleArray,
    private val b2: Double
) : CandidateScorer {

    private val inDim: Int = mean.size

    override fun score(input: MessageInput, candidate: OtpCandidate): Float {
        return scoreFeatures(candidate.features.toFloatArray())
    }

    fun scoreFeatures(features: FloatArray): Float {
        require(features.size == inDim) {
            "Expected $inDim features, got ${features.size}"
        }
        val xn = DoubleArray(inDim) { j ->
            (features[j].toDouble() - mean[j]) / std[j]
        }
        var logit = b2
        for (i in 0 until hiddenDim) {
            val row = w1[i]
            var h = b1[i]
            for (j in 0 until inDim) {
                h += xn[j] * row[j]
            }
            if (h > 0.0) {
                logit += h * w2[i]
            }
        }
        return sigmoid(logit).toFloat()
    }

    private fun sigmoid(x: Double): Double {
        return if (x >= 0.0) {
            val z = exp(-min(x, 60.0))
            1.0 / (1.0 + z)
        } else {
            val z = exp(max(x, -60.0))
            z / (1.0 + z)
        }
    }

    companion object {
        const val ASSET_FILE_NAME = "otp_scorer_model.json"
        const val EXPECTED_SCHEMA_VERSION = "v1_24f"
        const val EXPECTED_FEATURE_COUNT = 24

        fun fromAssets(context: Context, assetName: String = ASSET_FILE_NAME): MlCandidateScorer {
            return context.assets.open(assetName).use { stream ->
                fromInputStream(stream)
            }
        }

        fun fromInputStream(stream: InputStream): MlCandidateScorer {
            val json = stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            return fromJson(json)
        }

        fun fromJson(json: String): MlCandidateScorer {
            val root = SimpleJsonParser(json).parseObject()
            val schemaVersion = root.requireString("schema_version")
            val modelType = root.requireString("model_type")
            require(modelType == "mlp") {
                "Unsupported model_type '$modelType'; expected 'mlp'"
            }

            val threshold = root.requireDouble("threshold").toFloat()
            val hiddenDim = root.requireDouble("hidden_dim").toInt()
            val mean = root.requireDoubleArray("mean")
            val std = root.requireDoubleArray("std")
            val w1 = root.requireDoubleMatrix("w1")
            val b1 = root.requireDoubleArray("b1")
            val w2 = root.requireDoubleArray("w2")
            val b2 = root.requireDouble("b2")

            val featureNames = root["feature_names"] as? List<*>
            if (featureNames != null) {
                require(featureNames.size == mean.size) {
                    "feature_names length (${featureNames.size}) != mean length (${mean.size})"
                }
            }
            require(mean.isNotEmpty()) { "mean must be non-empty" }
            require(std.size == mean.size) { "std length (${std.size}) != mean length (${mean.size})" }
            for (i in std.indices) {
                require(std[i].isFinite() && std[i] > 0.0) { "Invalid std[$i]=${std[i]}" }
                require(mean[i].isFinite()) { "Invalid mean[$i]=${mean[i]}" }
            }
            require(hiddenDim > 0) { "hidden_dim must be > 0" }
            require(w1.size == hiddenDim) { "w1 rows (${w1.size}) != hidden_dim ($hiddenDim)" }
            require(b1.size == hiddenDim) { "b1 length (${b1.size}) != hidden_dim ($hiddenDim)" }
            require(w2.size == hiddenDim) { "w2 length (${w2.size}) != hidden_dim ($hiddenDim)" }
            for (i in w1.indices) {
                require(w1[i].size == mean.size) {
                    "w1[$i] length (${w1[i].size}) != inDim (${mean.size})"
                }
            }

            return MlCandidateScorer(
                schemaVersion = schemaVersion,
                modelType = modelType,
                threshold = threshold,
                hiddenDim = hiddenDim,
                mean = mean,
                std = std,
                w1 = w1,
                b1 = b1,
                w2 = w2,
                b2 = b2
            )
        }

        private fun Map<String, Any?>.requireString(key: String): String {
            return (this[key] as? String)
                ?: throw IllegalArgumentException("Missing or non-string field '$key'")
        }

        private fun Map<String, Any?>.requireDouble(key: String): Double {
            val value = (this[key] as? Number)?.toDouble()
                ?: throw IllegalArgumentException("Missing or non-numeric field '$key'")
            require(value.isFinite()) { "Non-finite field '$key'" }
            return value
        }

        private fun Map<String, Any?>.requireDoubleArray(key: String): DoubleArray {
            val list = (this[key] as? List<*>)
                ?: throw IllegalArgumentException("Missing or non-array field '$key'")
            return DoubleArray(list.size) { idx ->
                val v = (list[idx] as? Number)?.toDouble()
                    ?: throw IllegalArgumentException("Non-numeric element at $key[$idx]")
                require(v.isFinite()) { "Non-finite element at $key[$idx]" }
                v
            }
        }

        private fun Map<String, Any?>.requireDoubleMatrix(key: String): Array<DoubleArray> {
            val rows = (this[key] as? List<*>)
                ?: throw IllegalArgumentException("Missing or non-array field '$key'")
            return Array(rows.size) { r ->
                val row = (rows[r] as? List<*>)
                    ?: throw IllegalArgumentException("Non-array row at $key[$r]")
                DoubleArray(row.size) { c ->
                    val v = (row[c] as? Number)?.toDouble()
                        ?: throw IllegalArgumentException("Non-numeric element at $key[$r][$c]")
                    require(v.isFinite()) { "Non-finite element at $key[$r][$c]" }
                    v
                }
            }
        }
    }
}

/**
 * Minimal RFC-8259 JSON parser in pure Kotlin for loading model JSON without org.json stubs.
 */
private class SimpleJsonParser(private val src: String) {
    private var pos = 0

    fun parseObject(): Map<String, Any?> {
        skipWhitespace()
        val obj = readObject()
        skipWhitespace()
        require(pos == src.length) { "Unexpected trailing characters at index $pos" }
        return obj
    }

    private fun readValue(): Any? {
        skipWhitespace()
        require(pos < src.length) { "Unexpected end of JSON input" }
        return when (val ch = src[pos]) {
            '{' -> readObject()
            '[' -> readArray()
            '"' -> readString()
            't' -> readLiteral("true", true)
            'f' -> readLiteral("false", false)
            'n' -> readLiteral("null", null)
            '-', in '0'..'9' -> readNumber()
            else -> throw IllegalArgumentException("Unexpected character '$ch' at index $pos")
        }
    }

    private fun readObject(): Map<String, Any?> {
        expect('{')
        skipWhitespace()
        val result = LinkedHashMap<String, Any?>()
        if (peek('}')) {
            pos++
            return result
        }
        while (true) {
            skipWhitespace()
            val key = readString()
            skipWhitespace()
            expect(':')
            val value = readValue()
            result[key] = value
            skipWhitespace()
            if (peek(',')) {
                pos++
            } else {
                expect('}')
                return result
            }
        }
    }

    private fun readArray(): List<Any?> {
        expect('[')
        skipWhitespace()
        val result = ArrayList<Any?>()
        if (peek(']')) {
            pos++
            return result
        }
        while (true) {
            result.add(readValue())
            skipWhitespace()
            if (peek(',')) {
                pos++
            } else {
                expect(']')
                return result
            }
        }
    }

    private fun readString(): String {
        expect('"')
        val sb = StringBuilder()
        while (pos < src.length) {
            val ch = src[pos++]
            when (ch) {
                '"' -> return sb.toString()
                '\\' -> {
                    require(pos < src.length) { "Unterminated escape sequence" }
                    when (val esc = src[pos++]) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            require(pos + 4 <= src.length) { "Incomplete unicode escape" }
                            val code = src.substring(pos, pos + 4).toInt(16)
                            sb.append(code.toChar())
                            pos += 4
                        }
                        else -> throw IllegalArgumentException("Invalid escape '\\$esc'")
                    }
                }
                else -> sb.append(ch)
            }
        }
        throw IllegalArgumentException("Unterminated JSON string")
    }

    private fun readNumber(): Double {
        val start = pos
        if (peek('-')) pos++
        while (pos < src.length && src[pos] in '0'..'9') pos++
        if (peek('.')) {
            pos++
            while (pos < src.length && src[pos] in '0'..'9') pos++
        }
        if (peek('e') || peek('E')) {
            pos++
            if (peek('+') || peek('-')) pos++
            while (pos < src.length && src[pos] in '0'..'9') pos++
        }
        val token = src.substring(start, pos)
        return token.toDoubleOrNull()
            ?: throw IllegalArgumentException("Invalid JSON number '$token' at index $start")
    }

    private fun readLiteral(expected: String, value: Any?): Any? {
        if (!src.startsWith(expected, pos)) {
            throw IllegalArgumentException("Expected '$expected' at index $pos")
        }
        pos += expected.length
        return value
    }

    private fun skipWhitespace() {
        while (pos < src.length && src[pos].isWhitespace()) pos++
    }

    private fun peek(ch: Char): Boolean = pos < src.length && src[pos] == ch

    private fun expect(ch: Char) {
        require(pos < src.length && src[pos] == ch) {
            "Expected '$ch' at index $pos"
        }
        pos++
    }
}
