package com.example.arborscan_app

import android.app.Activity
import android.content.ClipData
import android.content.Intent
import androidx.core.content.FileProvider
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File

/** Scoped report handoff and document import. */
class ReportExport(private val activity: Activity) {
    companion object { const val REQUEST_SAVE = 1002; const val REQUEST_SENSOR = 1004 }
    private var pending: MethodChannel.Result? = null
    private var source: File? = null
    fun handle(call: MethodCall, result: MethodChannel.Result) {
        if (call.method !in listOf("save", "open", "share", "read_sensor")) { result.notImplemented(); return }
        if (pending != null) { result.error("busy", "PDF operation already running", null); return }
        try {
            if (call.method == "read_sensor") {
                pending = result
                activity.startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }, REQUEST_SENSOR)
                return
            }
            val root = File(activity.cacheDir, "report-export").canonicalFile
            val file = File(call.argument<String>("path") ?: "").canonicalFile
            require(file.parentFile == root && (file.extension == "pdf" || call.method == "save" && file.extension in listOf("csv", "json")) && file.isFile)
            val name = call.argument<String>("name") ?: "ArborScan.pdf"
            require(name.matches(Regex("[A-Za-z0-9_-]+\\.(pdf|csv|json)")) && name.endsWith(".${file.extension}"))
            if (call.method == "save") {
                pending = result; source = file
                activity.startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = when(file.extension) {
                        "csv" -> "text/csv"
                        "json" -> "application/json"
                        else -> "application/pdf"
                    }
                    putExtra(Intent.EXTRA_TITLE, name)
                }, REQUEST_SAVE)
            } else {
                val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.reportfiles", file)
                val intent = Intent(if (call.method == "share") Intent.ACTION_SEND else Intent.ACTION_VIEW).apply {
                    if (call.method == "share") { type = "application/pdf"; putExtra(Intent.EXTRA_STREAM, uri) }
                    else setDataAndType(uri, "application/pdf")
                    clipData = ClipData.newRawUri("PDF", uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                activity.startActivity(if (call.method == "share") Intent.createChooser(intent, "Поделиться PDF") else intent)
                result.success("opened")
            }
        } catch (_: Exception) {
            pending = null; source = null
            result.error("pdf_action_failed", "PDF action unavailable", null)
        }
    }
    fun onResult(code: Int, resultCode: Int, data: Intent?): Boolean {
        if (code == REQUEST_SENSOR) {
            val callback = pending ?: return true
            val uri = data?.data
            if (resultCode != Activity.RESULT_OK || uri == null) {
                pending = null
                callback.success(null)
                return true
            }
            Thread {
                val text = try {
                    activity.contentResolver.openInputStream(uri)?.use { input ->
                        val buffer = java.io.ByteArrayOutputStream()
                        val chunk = ByteArray(8192)
                        while (true) {
                            val n = input.read(chunk)
                            if (n < 0) break
                            require(buffer.size() + n <= 2 * 1024 * 1024)
                            buffer.write(chunk, 0, n)
                        }
                        buffer.toString("UTF-8")
                    }
                } catch (_: Exception) { null }
                activity.runOnUiThread {
                    pending = null
                    if (text == null) callback.error("read_failed", "Cannot read sensor CSV", null)
                    else callback.success(text)
                }
            }.start()
            return true
        }
        if (code != REQUEST_SAVE) return false
        val callback = pending ?: return true
        val file = source
        if (resultCode != Activity.RESULT_OK || data?.data == null) {
            pending = null; source = null; callback.success("cancelled"); return true
        }
        val uri = data.data!!
        Thread {
            val ok = try {
                requireNotNull(file)
                activity.contentResolver.openOutputStream(uri, "wt").use { out ->
                    requireNotNull(out); file.inputStream().use { it.copyTo(out) }; out.flush()
                }; true
            } catch (_: Exception) { false }
            activity.runOnUiThread {
                pending = null; source = null
                if (ok) callback.success("saved") else callback.error("write_failed", "Could not save PDF", null)
            }
        }.start()
        return true
    }
}
