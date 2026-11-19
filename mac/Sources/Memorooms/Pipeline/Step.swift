// Pipeline steps in run order. rawValue: the step's name in markers (.done_<name>), status.json, .steps/<name>.json and run.log.
import Foundation

extension Pipeline {
    enum Step: String, CaseIterable {
        case sample, models, frames, masks, colmap, scale, session, depth, split, mirrors
        case depthCons = "depth_cons"
        case photometric
        case initSplat = "init"
        case train

        /// Command line name of the step (Memorooms <command> ...).
        var command: String { self == .depthCons ? "depth-cons" : rawValue }
        /// Marker file written in the place folder after the step succeeds.
        var marker: String { ".done_" + rawValue }
        /// Name in the run report (Details › Copy report).
        var displayName: String {
            switch self {
            case .sample: "Downloading the sample"
            case .models: "Downloading tools"
            case .frames: "Reading the video"
            case .masks: "Masking people"
            case .colmap: "Retracing camera movement"
            case .scale: "Working out the size"
            case .session: "Preparing frames"
            case .depth: "Measuring distances"
            case .split: "Checking frame quality"
            case .mirrors: "Looking for mirrors"
            case .depthCons: "Making distances agree"
            case .photometric: "Evening out brightness"
            case .initSplat: "Building a first draft"
            case .train: "Refining the room"
            }
        }
    }
}
