package com.example.arborscan_app

import android.app.Activity
import android.app.AlertDialog
import android.os.Build
import android.provider.MediaStore
import android.content.Intent
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {

    private val channelName = "arborscan/ar_measure"
    private var pendingResult: MethodChannel.Result? = null
    private var video: VideoSession? = null
    private val requestCodeAr = 1001
    private val reportExport by lazy { ReportExport(this) }

    private var requestPhotoLocation = false

    private fun chooseGallery(result: MethodChannel.Result) {
        requestPhotoLocation = false
        val files = Intent(Intent.ACTION_GET_CONTENT).setType("image/*")
        val hasFiles = files.resolveActivity(packageManager) != null
        if (Build.VERSION.SDK_INT < 37 ||
            Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*").resolveActivity(packageManager) == null
        ) {
            result.success(hasFiles)
            return
        }
        val choices = mutableListOf("Фото с запросом GPS")
        if (hasFiles) choices.add("Обычный выбор из файлов")
        AlertDialog.Builder(this)
            .setTitle("Место съёмки из EXIF")
            .setItems(choices.toTypedArray()) { _, index ->
                requestPhotoLocation = index == 0
                result.success(true)
            }
            .setOnCancelListener { result.error("selection_cancelled", null, null) }
            .show()
    }

    // Keep image_picker responsible for the original bytes, cancellation and
    // activity result. Only change its single-image intent after explicit opt-in.
    @Deprecated("Compatibility with the pinned image_picker Android plugin")
    override fun startActivityForResult(intent: Intent, requestCode: Int) {
        if (requestPhotoLocation && Build.VERSION.SDK_INT >= 37 &&
            intent.action == Intent.ACTION_GET_CONTENT && intent.type == "image/*" &&
            !intent.getBooleanExtra(Intent.EXTRA_ALLOW_MULTIPLE, false)
        ) {
            requestPhotoLocation = false
            val picker = Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*").apply {
                // EXTRA_REQUEST_LOCATION_METADATA_ACCESS is newer than compileSdk 36.
                putExtra("android.provider.extra.REQUEST_LOCATION_METADATA_ACCESS", true)
            }
            try {
                super.startActivityForResult(picker, requestCode)
                return
            } catch (_: android.content.ActivityNotFoundException) {
                // Picker disappeared between availability check and launch.
            }
        }
        super.startActivityForResult(intent, requestCode)
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        video = VideoSession(this,flutterEngine.dartExecutor.binaryMessenger)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "arborscan/report_export")
            .setMethodCallHandler { call, result -> reportExport.handle(call, result) }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "arborscan/image_selection")
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "canPickGalleryImage" -> chooseGallery(result)
                    else -> result.notImplemented()
                }
            }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "start" -> {
                        if (pendingResult != null) {
                            result.error("busy", "AR measurement is already running", null)
                            return@setMethodCallHandler
                        }

                        pendingResult = result
                        val intent = Intent(this, ArMeasureActivity::class.java)
                        startActivityForResult(intent, requestCodeAr)
                    }

                    else -> result.notImplemented()
                }
            }
    }

    override fun cleanUpFlutterEngine(flutterEngine: FlutterEngine) {
        video?.close()
        video = null
        super.cleanUpFlutterEngine(flutterEngine)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (video?.onResult(requestCode,resultCode,data)==true) return
        if (reportExport.onResult(requestCode, resultCode, data)) return

        if (requestCode != requestCodeAr) return

        val callback = pendingResult
        pendingResult = null

        if (callback == null) return

        if (resultCode == Activity.RESULT_OK) {
            callback.success(data?.getStringExtra(ArMeasureActivity.EXTRA_RESULT_JSON))
        } else {
            val message = data?.getStringExtra(ArMeasureActivity.EXTRA_ERROR_MESSAGE)
            if (message != null) {
                callback.error("ar_unavailable", message, null)
            } else {
                callback.success(null)
            }
        }
    }
}
