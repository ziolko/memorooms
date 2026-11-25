// Run details and the report for tech support.
import AppKit
import SwiftUI

/// Run details (for tech support), filling the left side of the place screen: the error in English (from run.log), copying the report,
/// the log file and the log tail (live from the run, otherwise from the place's output.log), following new lines.
struct DetailsView: View {
    @EnvironmentObject var job: Job
    let place: Place
    @State var copied = false
    var body: some View {
        let r = RunReport(place: place, job: job)
        VStack(alignment: .leading, spacing: 10) {
            // step times only in the report (Copy report), not on screen
            if let p = r.problem { Text(p).font(.caption).foregroundStyle(.red).textSelection(.enabled).fixedSize(horizontal: false, vertical: true) }
            HStack {
                Button(copied ? "Copied" : "Copy report") {
                    NSPasteboard.general.clearContents(); NSPasteboard.general.setString(r.text, forType: .string)
                    copied = true; DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copied = false }
                }
                Button("Show log file") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: r.logPath)]) }
            }.controlSize(.small)
            ScrollViewReader { sv in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 1) {
                        ForEach(Array(r.lines.enumerated()), id: \.offset) { i, l in Text(l).font(.system(size: 10, design: .monospaced)).id(i) }
                    }.frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .onAppear { if !r.lines.isEmpty { sv.scrollTo(r.lines.count - 1, anchor: .bottom) } }
                .onChange(of: r.lines.count) { _, n in if n > 0 { sv.scrollTo(n - 1, anchor: .bottom) } }
            }
        }
    }
}

/// Place run report: steps (English name, time or state) from run.log, error, log tail, text to copy.
struct RunReport {
    var steps = [(id: Pipeline.Step, name: String, status: String)]()                // status: time or state
    var problem: String? = nil
    var lines = [String]()
    var logPath = ""                                                          // output.log, or run.log for runs from older versions
    var text = ""

    @MainActor init(place: Place, job: Job) {
        // step states and times from status.json (RunStatus; times of steps done in earlier runs are kept)
        let files = place.files, status = RunStatus.load(files.dir)
        logPath = files.outputLog
        let running = job.running && job.isFor(place)
        for (id, _) in Job.plan {
            let liveState = running ? job.steps.first { $0.id == id }?.state : nil, saved = status?[id]
            let stepStatus: String
            if liveState == .running { stepStatus = "working…" }
            else if saved?.state == .done { stepStatus = saved?.seconds.map(formatDuration) ?? "done" }
            else if saved?.state == .failed { stepStatus = "failed" }
            else if saved?.state == .stopped { stepStatus = "stopped" }
            else { stepStatus = "–" }
            steps.append((id, id.displayName, stepStatus))
        }
        if let status, status.state == .failed {
            let name = status.currentStep?.displayName ?? "A step"
            if let signal = status.signal { problem = "\(name) stopped unexpectedly (crash, signal \(signal))." }
            else if let code = status.code { problem = "\(name) ended with an error (code \(code))." }
            else { problem = "\(name) failed." }
            if let message = status.message { problem! += " Message: " + message }
            if let free = status.lowDisk { problem! += String(format: " Disk almost full: %.1f GB free.", Double(free) / 1e9) }
        }
        // log: live (this run), otherwise the tail of output.log (runs from older versions: run.log)
        if running || (job.isFor(place) && !job.log.isEmpty) { lines = job.log }
        else {
            if !FileManager.default.fileExists(atPath: files.outputLog) { logPath = files.runLog }
            let log = (try? String(contentsOfFile: logPath, encoding: .utf8)) ?? ""
            lines = Array(log.split(separator: "\n", omittingEmptySubsequences: false).map(String.init).suffix(300))
        }
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        let fov = place.fieldOfView.map { String(format: "%.0f° (%@)", $0, $0 < 80 ? "not 0.5× camera" : "0.5× camera") } ?? "not measured yet"
        let header = "\(Brand.name) report\nMemory: \(place.title)\nVideo: \(place.video ?? "-")\nField of view: \(fov)\nmacOS: \(os)\n\n"
        let stepsText = "Steps:\n" + steps.map { "  \($0.name): \($0.status)" }.joined(separator: "\n") + "\n"
        let problemText = problem.map { "\nProblem: \($0)\n" } ?? ""
        let logText = "\nLog (last \(min(lines.count, 200)) lines):\n" + lines.suffix(200).joined(separator: "\n") + "\n"
        text = header + stepsText + problemText + logText
    }
}
