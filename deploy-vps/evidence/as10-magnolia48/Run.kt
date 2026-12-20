package org.arborscan.magnolia48
import android.app.Instrumentation

import android.net.Uri
import android.os.Bundle
import com.example.arborscan_app.VideoFrames
import org.json.JSONObject
import java.io.File

class Run: Instrumentation() {
 override fun onCreate(arguments: Bundle?) { start() }
 @Suppress("UNCHECKED_CAST")
 override fun onStart() {
  val c=targetContext
  try {
   val pool=java.util.concurrent.Executors.newFixedThreadPool(2)
   try {
    c.assets.list("videos")!!.sorted().map { name -> pool.submit {
    val result=File(c.filesDir,"$name.json")
    if(result.exists()) return@submit
    val tmp=File(c.cacheDir,name)
    tmp.mkdirs()
    try {
     val mp=File(tmp,"input.mp4")
     c.assets.open("videos/$name").use { input -> mp.outputStream().use { input.copyTo(it) } }
     val f=VideoFrames(tmp)
     f.read(c,Uri.fromFile(mp)) {}
     check(f.width==360 && f.height==640)
     val t=f.trees.firstOrNull()
     val base=t?.get("points") as? List<List<Double>>
     val data=JSONObject(mapOf("trees" to f.trees.size,"failed" to f.modelError,"times" to f.times,"sky" to (t?.get("sky")==true)))
     if(base!=null){
      val track=f.track(mapOf("tree" to 0,"contour" to (t["sky"]==true),"0" to base.withIndex().associate{it.index.toString() to it.value})){}
      data.put("top",JSONObject(track))
      data.put("tip",org.json.JSONArray(base[3]))
      File(c.filesDir,"$name.png").writeBytes(t["mask"] as ByteArray)
      File(tmp,"0.jpg").copyTo(File(c.filesDir,"$name.jpg"),overwrite=true)
     }
     result.writeText(data.toString())
     sendStatus(1,Bundle().apply { putString("stream","$name trees="+f.trees.size+" frames="+f.times.size+" start=$base\n") })
    } finally {tmp.deleteRecursively()}
    } }.forEach { it.get() }
   } finally {pool.shutdownNow()}
   finish(-1,Bundle().apply{putString("stream","ok")})
  }catch(t:Throwable){finish(0,Bundle().apply{putString("stream",t.stackTraceToString())})}
 }
}