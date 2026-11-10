// motion.json: written by the iPhone app (100 Hz IMU in the host clock, same clock as the frames), read by the Mac app (scale, vertical).
// {"columns": [...], "units": "...", "samples": [[t, ax, ay, az, gx, gy, gz, rx, ry, rz], ...]}: user acceleration [g], gravity [g],
// rotation rate [rad/s] in the phone's frame (CoreMotion: x to the right, y up the screen, z toward the viewer).

public enum MotionFile {
    public static let fileName = "motion.json"
    public static let columnsKey = "columns", unitsKey = "units", samplesKey = "samples"
    public static let columns = ["t", "ax", "ay", "az", "gx", "gy", "gz", "rx", "ry", "rz"]
    public static let units = "s (host clock), g, g, rad/s; device axes (CoreMotion)"
    /// Column of the time, and of the x component of each vector (y, z follow).
    public static let time = 0, acceleration = 1, gravity = 4, rotationRate = 7
}
