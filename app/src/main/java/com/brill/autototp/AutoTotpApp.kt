package com.brill.autototp

import android.app.Application
import android.util.Log
import com.brill.autototp.capsule.LiveAlertCapsuleManager
import com.brill.autototp.clipboard.ClipboardHelper
import com.brill.autototp.data.Prefs
import com.brill.autototp.extractor.CandidateScorer
import com.brill.autototp.extractor.HeuristicCandidateScorer
import com.brill.autototp.extractor.MlCandidateScorer
import com.brill.autototp.extractor.OtpExtractor

class AutoTotpApp : Application() {
    lateinit var prefs: Prefs
        private set
    lateinit var extractor: OtpExtractor
        private set
    lateinit var clipboardHelper: ClipboardHelper
        private set
    lateinit var capsuleManager: LiveAlertCapsuleManager
        private set
    var isMlScorerActive: Boolean = false
        private set
    var activeScorerLabel: String = "Heuristic"
        private set

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)

        val scorer: CandidateScorer = runCatching {
            val ml = MlCandidateScorer.fromAssets(this)
            isMlScorerActive = true
            activeScorerLabel = "TinyMLP (6KB 离线模型)"
            Log.i(
                TAG,
                "Loaded ML scorer: type=${ml.modelType} schema=${ml.schemaVersion} hidden=${ml.hiddenDim} threshold=${ml.threshold}"
            )
            ml
        }.getOrElse { err ->
            isMlScorerActive = false
            activeScorerLabel = "Heuristic"
            Log.w(TAG, "Failed to load ML scorer, falling back to Heuristic: ${err.message}")
            HeuristicCandidateScorer()
        }

        extractor = OtpExtractor(scorer = scorer)
        clipboardHelper = ClipboardHelper(this)
        capsuleManager = LiveAlertCapsuleManager(this)
    }

    companion object {
        private const val TAG = "AutoTotpApp"
    }
}
