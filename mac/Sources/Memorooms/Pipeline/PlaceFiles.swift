// Paths of the files and folders in a place folder (the working folder of one memory), shared by the steps, the run and the window.
import Foundation

struct PlaceFiles {
    let dir: String
    init(_ dir: String) { self.dir = dir }
    /// A path relative to the place folder.
    func path(_ relative: String) -> String { "\(dir)/\(relative)" }

    // place
    var placeJSON: String { "\(dir)/place.json" }                              // PlaceInfo
    var thumb: String { "\(dir)/thumb.jpg" }
    var capture: String { "\(dir)/capture" }                                   // the recording (iPhone session, chosen video, sample)
    var sampleVideo: String { "\(dir)/capture/video.mov" }                     // downloaded by the sample step

    // run (Pipeline.run, Progress.swift)
    var statusJSON: String { "\(dir)/status.json" }                           // RunStatus
    var runLog: String { "\(dir)/run.log" }                                   // step markers
    var outputLog: String { "\(dir)/output.log" }                             // all output
    var pipelineLock: String { "\(dir)/.pipeline.lock" }
    var stepsDir: String { "\(dir)/.steps" }
    /// Progress and error file of a step process.
    func stepFile(_ step: Pipeline.Step) -> String { "\(stepsDir)/\(step.rawValue).json" }
    /// Marker of a finished step.
    func marker(_ step: Pipeline.Step) -> String { "\(dir)/\(step.marker)" }

    // frames
    var videoJSON: String { "\(dir)/video.json" }                             // Frames.Video
    var viewJSON: String { "\(dir)/view.json" }                               // Frames.View
    var validPNG: String { "\(dir)/valid.png" }
    var framesDir: String { "\(dir)/video" }
    /// Video frame by its file name (FrameRec.file, f_<n>.jpg).
    func frame(_ file: String) -> String { "\(dir)/video/\(file)" }
    var undistortedList: String { "\(dir)/video/.undistorted" }               // frames already undistorted (session)

    // masks
    var keyframesJSON: String { "\(dir)/keyframes.json" }                     // Masks.Keyframes
    var masksDir: String { "\(dir)/masks" }
    /// Person mask of a frame (by the frame's file name, f_<n>.jpg -> f_<n>.png).
    func mask(_ frameFile: String) -> String { "\(dir)/masks/\(frameFile.dropLast(4)).png" }

    // colmap
    var colmapDir: String { "\(dir)/colmap" }
    var colmapImages: String { "\(dir)/colmap/images" }                       // keyframe links
    var colmapMasks: String { "\(dir)/colmap/masks" }                         // full-resolution masks
    var colmapDatabase: String { "\(dir)/colmap/database.db" }
    var colmapSparse: String { "\(dir)/colmap/sparse" }                       // models (sparse/<n>)
    var colmapModel: String { "\(dir)/colmap/model" }
    var colmapPoints: String { "\(dir)/colmap/points_colmap.json" }
    var metricScale: String { "\(dir)/colmap/metric_scale.json" }

    // session (frames named by base name, without extension)
    var sessionDir: String { "\(dir)/session" }
    var sessionIndex: String { "\(dir)/session/index.json" }                  // Session.Index
    var sessionPoints: String { "\(dir)/session/points.json" }
    var sessionLidar: String { "\(dir)/session/lidar.json" }                  // LiDAR depth as points (Depth, DepthCons; iPhone Pro recordings)
    var goodFrames: String { "\(dir)/session/good_frames.json" }              // Split.GoodFrames
    var splitJSON: String { "\(dir)/session/split.json" }
    var sessionGains: String { "\(dir)/session/gains.json" }                 // FrameGains.Saved: log brightness gain per session frame, tone mapping mode
    var sessionFramesDir: String { "\(dir)/session/frames" }
    var sessionTexDir: String { "\(dir)/session/tex" }
    var sessionMasksDir: String { "\(dir)/session/masks" }
    func sessionFrame(_ base: some StringProtocol) -> String { "\(dir)/session/frames/\(base).jpg" }
    var photometric: String { "\(dir)/session/photometric.json" }               // Photometric.Saved: tone curves, typical curve, color terms
    var framesCalDir: String { "\(dir)/session/frames_cal" }                     // training frames re-rendered to one look (Photometric)
    func frameCal(_ base: some StringProtocol) -> String { "\(dir)/session/frames_cal/\(base).jpg" }
    func sessionTex(_ base: some StringProtocol) -> String { "\(dir)/session/tex/\(base).jpg" }
    func sessionMask(_ base: some StringProtocol) -> String { "\(dir)/session/masks/\(base).png" }
    var depthDA3P: String { "\(dir)/session/depth/da3p" }                     // DA3 depth fitted to COLMAP points (depth)
    var depthDA3C: String { "\(dir)/session/depth/da3c" }                     // consistent depth (depth-cons)
    var depthPrior: String { "\(dir)/session/depth/prior" }                   // init
    var depthPriorConf: String { "\(dir)/session/depth/prior_conf" }
    func depthDA3PFile(_ base: some StringProtocol) -> String { "\(dir)/session/depth/da3p/\(base).bin" }
    func depthDA3CFile(_ base: some StringProtocol) -> String { "\(dir)/session/depth/da3c/\(base).bin" }
    func depthPriorFile(_ base: some StringProtocol) -> String { "\(dir)/session/depth/prior/\(base).bin" }
    func depthPriorConfFile(_ base: some StringProtocol) -> String { "\(dir)/session/depth/prior_conf/\(base).png" }

    // splat
    var splatDir: String { "\(dir)/splat" }
    var initPLY: String { "\(dir)/splat/init.ply" }
}
