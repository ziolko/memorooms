// Working screen: stages, notes and the frame slideshow.
import AVFoundation
import AppKit
import SwiftUI

struct WorkingView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var job: Job
    let place: Place
    @State var details = false                                                // the log instead of the frames on the left
    @State var confirmingStop = false
    var body: some View {
        HStack(spacing: 0) {
            Group {
                if details && started {
                    DetailsView(place: place).font(.callout)
                        .padding(.horizontal, 20).padding(.top, 84).padding(.bottom, 20)   // below “‹ My memories”
                        .background(Color.black).environment(\.colorScheme, .dark)
                } else {
                    FramesShow(place: place)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity).clipped()
                .overlay(alignment: .top) {                                    // “‹ My memories” as in the memory preview (Preview.swift)
                    HStack { BackToMemories { app.reload(); app.screen = .home }; Spacer() }
                        .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
                        .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
                        .foregroundStyle(.white)
                }
            // scrolling panel: expanded details don't enlarge the window
            GeometryReader { panel in ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 22) {
                if waiting { waitingPanel } else { jobPanel }
            }
            .padding(32).frame(width: 400).frame(minHeight: panel.size.height, alignment: .top)
            } }.frame(width: 400)
            .background(Color(nsColor: .windowBackgroundColor))
        }
    }

    /// Processing of this place is running or has run before (run.log): only then is there a log to show.
    var started: Bool { (job.running && job.isFor(place)) || !place.notStarted }

    /// Switches the left side between the frames and the log; shown once processing has started.
    @ViewBuilder var detailsButton: some View {
        if started {
            Button { withAnimation(.easeInOut(duration: 0.15)) { details.toggle() } } label: {
                Label(details ? "Hide details" : "Details", systemImage: details ? "photo" : "text.alignleft").contentShape(Rectangle())
            }.buttonStyle(.plain).font(.callout).foregroundStyle(.secondary)
        }
    }

    /// Another memory is being created: this one can only wait in the queue (the job's steps and log belong to the other one).
    var waiting: Bool { job.running && !job.isFor(place) }

    @ViewBuilder var waitingPanel: some View {
        let queued = app.isQueued(place)
        VStack(alignment: .leading, spacing: 6) {
            Text(queued ? "In the queue" : place.notStarted ? "Ready to start" : "Not finished").font(.title.weight(.semibold))
            Text(place.title).foregroundStyle(.secondary)
        }
        if place.narrowLens { LensNote() }
        if MemoryNote.needed { MemoryNote() }
        Text(queued ? "It starts by itself as soon as the memory being created now is done."
                    : "Another memory is being created right now. Add this one to the queue and it starts by itself when that one is done.")
            .fixedSize(horizontal: false, vertical: true)
        HStack {
            if queued { Button("Remove from Queue") { app.dequeue(place) } }
            else { Button { app.enqueue(place) } label: { Label("Add to Queue", systemImage: "text.badge.plus") }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction) }
        }
        Spacer()
        detailsButton
    }

    @ViewBuilder var jobPanel: some View {
                VStack(alignment: .leading, spacing: 6) {
                    Text(job.problem?.title ?? "Creating your memory").font(.title.weight(.semibold))
                    Text(place.title).foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 18) {
                    ForEach(visibleStages, id: \.title) { stage in StageRow(stage: stage) }
                }
                if place.narrowLens { LensNote() }
                if MemoryNote.needed { MemoryNote() }
                if !job.running && !ModelStore.ready { ModelsNote() }               // before the first run
                if let problem = job.problem {
                    Text(problem.advice).fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button { app.resume(place) } label: {
                            switch job.failedStep {
                            case .notStarted: Label("Start", systemImage: "play.fill")
                            case .stopped: Text("Continue")
                            default: Text("Try again")
                            }
                        }
                        .buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                        if job.failedStep == .notStarted { AddToExisting(place: place) }
                    }
                } else {
                    Text(timeLeftText).foregroundStyle(.secondary).monospacedDigit()
                    Text("You can keep using your Mac. We'll let you know when your memory is ready.").font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button("Stop…") { confirmingStop = true }                // with confirmation: the interrupted part is redone
                            .confirmationDialog("Stop making this memory?", isPresented: $confirmingStop) {
                                Button("Stop", role: .destructive) { job.stop() }
                                Button("Keep Working", role: .cancel) {}
                            } message: { Text(Job.stopWarning) }
                    }
                }
                Spacer()
                detailsButton
    }

    /// Stages to list: a download stage (“models”, “sample”) is hidden when all its steps were skipped.
    var visibleStages: [Job.Stage] {
        Job.stages.filter { stage in
            let allSkippedDownloads = stage.steps.allSatisfy { id in
                [.models, .sample].contains(id) && job.steps.first { $0.id == id }?.state == .skipped
            }
            return !allSkippedDownloads
        }
    }

    /// “About 5 minutes left”, or a placeholder until the pace is known.
    var timeLeftText: String {
        guard let eta = job.eta else { return "Working out how long this will take…" }
        let time = humanTime(eta)
        return time.prefix(1).uppercased() + time.dropFirst() + " left"
    }
}

/// Lens notice (video not shot at 0.5×).
/// Note before the first run: models will be downloaded (step "models", ModelStore.swift).
struct ModelsNote: View {
    static var text: String { "To keep your videos private, Memorooms does all its processing on your Mac using on-device machine vision. The first time, it downloads the machine vision models it needs (\(ModelStore.sizeText)). After that, they're ready whenever you are." }
    var body: some View {
        Label { Text(ModelsNote.text).font(.callout).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "lock.shield").foregroundStyle(.tint) }
            .padding(12).background(RoundedRectangle(cornerRadius: 12).fill(Color.accentColor.opacity(0.10)))
    }
}

struct LensNote: View {
    var body: some View {
        Label { Text(Place.narrowNote).font(.callout).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "camera.aperture").foregroundStyle(.orange) }
            .padding(12).frame(maxWidth: .infinity, alignment: .leading).background(RoundedRectangle(cornerRadius: 12).fill(Color.orange.opacity(0.12)))
    }
}

/// Warning on a Mac with less than 16 GB of RAM: processing may run out of it.
struct MemoryNote: View {
    static let needed: Bool = {
        if let gb = ProcessInfo.processInfo.environment["MEMOROOMS_MEMORY_GB"].flatMap(Double.init) { return gb < 16 }   // diagnostics: pretend memory size
        return ProcessInfo.processInfo.physicalMemory < 16 << 30
    }()
    var body: some View {
        Label { Text("This Mac has less than 16 GB of RAM. That may not be enough: processing can take much longer or stop partway.").font(.callout).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "memorychip").foregroundStyle(.orange) }
            .padding(12).frame(maxWidth: .infinity, alignment: .leading).background(RoundedRectangle(cornerRadius: 12).fill(Color.orange.opacity(0.12)))
    }
}

struct StageRow: View {
    @EnvironmentObject var job: Job
    let stage: Job.Stage
    /// The stage's description; in a second pass after a mirror was found (the stages it repeats): why they run again.
    var detail: String {
        let repeated: Set<Pipeline.Step> = [.colmap, .scale, .session, .depth, .split, .mirrors]
        if job.again == .mirrors, stage.steps.contains(where: repeated.contains) {
            return "Found a mirror – going over your steps again so the reflection isn't mistaken for a room."
        }
        return stage.detail
    }
    var body: some View {
        let state = job.stageState(stage)
        let tint: Color = switch state {
        case .done: .green
        case .running: .accentColor
        case .failed: .red
        default: .secondary
        }
        let symbol = switch state {
        case .done: "checkmark"
        case .failed: "exclamationmark"
        default: stage.symbol
        }
        HStack(alignment: .center, spacing: 14) {                             // icon centered in the row (name, or name + description + bar)
            ZStack {
                Circle().fill(tint.opacity(state == .pending ? 0.1 : 0.18))
                Image(systemName: symbol).font(.system(size: 17, weight: .medium)).foregroundStyle(tint)
            }.frame(width: 40, height: 40)
            VStack(alignment: .leading, spacing: 4) {
                Text(stage.title).font(.headline).foregroundStyle(state == .pending ? .secondary : .primary)
                if state == .running {
                    Text(detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    ProgressView(value: job.stageFrac(stage)).controlSize(.small)
                }
            }
        }
    }
}

/// Video frames on the big screen while working (slideshow with crossfade and slow zoom); before frames are extracted - the thumbnail.
struct FramesShow: View {
    let place: Place
    @State var files = [String]()
    @State var slide = 0
    @State var image: NSImage? = nil
    @State var zoom = false
    var body: some View {
        Color.black.overlay {                                                 // the photo fills the space but doesn't determine the layout
            if let image {
                Image(nsImage: image).resizable().scaledToFill()
                    .scaleEffect(zoom ? 1.08 : 1.0).animation(.linear(duration: files.isEmpty ? 60 : 3.5), value: zoom)
                    .id(slide).transition(.opacity.animation(.easeInOut(duration: 1)))
            }
        }.clipped()
        // loop in the view's task (survives the panel refreshing every second; Timer.publish in the view struct was recreated and never fired)
        .task(id: place.id) {
            while !Task.isCancelled { refresh(); next(); try? await Task.sleep(for: .seconds(3.5)) }
        }
    }
    @State var keyframesFinal = false
    /// Up to ~60 frames evenly from the whole video, in order: keyframes (sharpest in their neighborhood, keyframes.json after the masks step) - then the list
    /// no longer changes; before that, all frames extracted so far (list refreshed every slide, so it doesn't get stuck at the start of the video).
    func refresh() {
        if keyframesFinal { return }
        let placeFiles = place.files
        var names = [String]()
        if let keyframesData = try? Data(contentsOf: URL(fileURLWithPath: placeFiles.keyframesJSON)),
           let keyframes = try? JSONDecoder().decode(Masks.Keyframes.self, from: keyframesData),
           let frames = (try? Frames.Video.load(placeFiles.videoJSON))?.frames {
            names = keyframes.key.compactMap { index in index < frames.count ? frames[index].file : nil }
            keyframesFinal = !names.isEmpty
        }
        if names.isEmpty { names = ((try? FileManager.default.contentsOfDirectory(atPath: placeFiles.framesDir)) ?? []).filter { $0.hasSuffix(".jpg") }.sorted() }
        guard !names.isEmpty else { return }
        let step = max(1.0, Double(names.count) / 60)
        let picked = stride(from: 0.0, to: Double(names.count), by: step).map { placeFiles.frame(names[Int($0)]) }
        if picked != files {                                                  // same position in the video after the list changes
            let position = files.isEmpty ? 0 : Double(slide % files.count) / Double(files.count)
            files = picked; slide = Int(position * Double(picked.count))
        }
    }
    func next() {
        // no frames (downloading models, start of the frames step): just the thumbnail, once, with a slow zoom, instead of crossfading to the same image every slide
        if files.isEmpty {
            guard image == nil, let thumb = NSImage(contentsOf: place.thumb) else { return }
            image = thumb; zoom = false; DispatchQueue.main.async { zoom = true }
            return
        }
        let frame = FrameLook.load(files[slide % files.count], place.dir)
        if let frame { withAnimation { image = frame; slide += 1 } }
        if ProcessInfo.processInfo.environment["MEMOROOMS_SHOT"] != nil { print("slide \(slide) of \(files.count)") }   // diagnostics
        zoom = false; DispatchQueue.main.async { zoom = true }
    }
}
