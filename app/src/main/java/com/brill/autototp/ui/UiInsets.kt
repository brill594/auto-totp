package com.brill.autototp.ui

import android.view.View
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat

/**
 * Applies edge-to-edge window insets so the top breadcrumb bar sits cleanly below the
 * system status bar and display cutout, and bottom content clears the navigation bar.
 */
fun AppCompatActivity.applySafeSystemBarInsets(target: View) {
    WindowCompat.setDecorFitsSystemWindows(window, false)
    val initialLeft = target.paddingLeft
    val initialTop = target.paddingTop
    val initialRight = target.paddingRight
    val initialBottom = target.paddingBottom

    ViewCompat.setOnApplyWindowInsetsListener(target) { view, windowInsets ->
        val safeInsets = windowInsets.getInsets(
            WindowInsetsCompat.Type.statusBars() or
                WindowInsetsCompat.Type.displayCutout() or
                WindowInsetsCompat.Type.navigationBars()
        )
        view.setPadding(
            initialLeft + safeInsets.left,
            initialTop + safeInsets.top,
            initialRight + safeInsets.right,
            initialBottom + safeInsets.bottom
        )
        windowInsets
    }
    ViewCompat.requestApplyInsets(target)
}
