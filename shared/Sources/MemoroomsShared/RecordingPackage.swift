// <session id>.memorooms: one recording as a single file (shared from the iPhone, opened by the Mac app).
// A ZIP archive of a folder with the files the iPhone sends over the network (recording.json, motion.json, depth.bin if present,
// video.mov). Declared as the type com.memorooms.recording (conforms to public.zip-archive): exported in ios/project.yml,
// imported in mac/make_app.sh.
import Foundation

public enum RecordingPackage {
    public static let typeIdentifier = "com.memorooms.recording"
    public static let fileExtension = "memorooms"
    public static let videoName = "video.mov"
    /// Files of a recording that go into the package (and over the network), in this order; only video.mov is required.
    public static let fileNames = [RecordingInfo.fileName, MotionFile.fileName, DepthFile.fileName, videoName]
}
