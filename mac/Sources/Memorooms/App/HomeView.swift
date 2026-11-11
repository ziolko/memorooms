// Home screen: the grid of memories, samples and the new memory tile.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Main screen: window title bar (“How to Record”),
/// full-width grid of places (Zip-NeRF samples at the end, SampleCard); a video, photo folder or .memorooms file can be dropped anywhere on the window.
struct HomeView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var peer: PeerReceiver
    @State var dropping = false
    var scroll = true                                                         // false: no scrolling (diagnostic snapshot)

    var body: some View {
        VStack(spacing: 0) {
            if scroll {
                ScrollViewReader { proxy in
                    ScrollView { content }
                        .onChange(of: app.latest) { _, id in if let id { withAnimation { proxy.scrollTo(id, anchor: .center) } } }
                }
            } else { content }
        }
        .overlay {
            if dropping {
                RoundedRectangle(cornerRadius: 14).strokeBorder(Color.accentColor, lineWidth: 3).background(Color.accentColor.opacity(0.06))
                    .overlay { Label("Drop a video, a folder of photos or a Memorooms recording", systemImage: "film").font(.title3.weight(.semibold)).foregroundStyle(.tint) }
                    .padding(10).allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $dropping) { items in
            _ = items.first?.loadObject(ofClass: URL.self) { u, _ in
                guard let u else { return }
                if RecordingImport.isPackage(u) || Thumbs.isFolder(u) || UTType(filenameExtension: u.pathExtension)?.conforms(to: .movie) == true {
                    Task { @MainActor in app.add(u) }
                }
            }
            return true
        }
        .alert(app.notice ?? "", isPresented: Binding(get: { app.notice != nil }, set: { if !$0 { app.notice = nil } })) { Button("OK") {} }
    }

    /// “How to Record” in the “Memories” header row.
    static func tipsButton(_ show: Binding<Bool>) -> some View {
        Button { show.wrappedValue.toggle() } label: { Label("How to Record", systemImage: "questionmark.circle").labelStyle(.titleAndIcon) }
            .popover(isPresented: show, arrowEdge: .bottom) { TipsView().padding(20).frame(width: 560) }
    }

    /// Always a grid of tiles (no separate welcome screen; Zip-NeRF samples at the end).
    var content: some View { PlacesGrid().padding(.horizontal, 32).padding(.top, 8).padding(.bottom, 28) }   // top: right below the title bar
}

/// Downloadable Zip-NeRF sample: thumbnail with a “Sample” badge; clicking opens a dialog saying where the video comes from (not our recording),
/// with its size and time, then the download and regular processing (AppModel.startSample).
struct SampleCard: View {
    @EnvironmentObject var app: AppModel
    let sample: Samples.Item
    @State var hovered = false
    @State var asking = false
    @State var deleting = false
    var body: some View {
        Button { asking = true } label: {
            VStack(alignment: .leading, spacing: 10) {
                Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)
                    .overlay { if let u = Samples.thumb(sample.id), let im = NSImage(contentsOf: u) { Image(nsImage: im).resizable().scaledToFill() } }
                    .overlay(alignment: .topLeading) { SampleBadge().padding(8) }
                    .overlay(alignment: .bottomTrailing) {
                        Label("Try it", systemImage: "arrow.down.circle.fill").font(.callout.weight(.semibold))
                            .padding(.horizontal, 10).padding(.vertical, 5).background(.regularMaterial, in: Capsule()).padding(8).opacity(hovered ? 1 : 0)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(hovered ? 0.25 : 0.08), lineWidth: 1))
                    .shadow(color: .black.opacity(hovered ? 0.18 : 0.08), radius: hovered ? 10 : 4, y: hovered ? 4 : 2)
                VStack(alignment: .leading, spacing: 4) {
                    Text(sample.title).font(.body.weight(.semibold)).lineLimit(1)
                    Text("Sample from Zip-NeRF · Google Research").font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(Samples.notOurs)
        .contextMenu { remove }
        .overlay(alignment: .topTrailing) {                                    // like “…” on memory tiles
            if hovered {
                Menu { remove } label: { Image(systemName: "ellipsis").font(.body.weight(.bold)).frame(width: 26, height: 26) }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .background(.regularMaterial, in: Circle()).padding(8)
            }
        }
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.15), value: hovered)
        .popover(isPresented: $asking, arrowEdge: .bottom) { ask }
        .confirmationDialog("Delete the “\(sample.title)” sample?", isPresented: $deleting) {
            Button("Delete", role: .destructive) { app.hiddenSamples.insert(sample.id) }
        } message: { Text("It won't be shown here again.") }
    }

    var remove: some View { Button("Delete…", role: .destructive) { deleting = true } }   // like “Delete…” for memories: with confirmation

    var ask: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Try the \(sample.title) sample").font(.headline)
            Text(Samples.notOurs).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 14) {
                Link("Zip-NeRF project", destination: Samples.projectURL)
                Link("CC BY 4.0 license", destination: Samples.licenseURL)
            }.font(.callout)
            Text("Memorooms downloads the video (\(sample.sizeText)) and then makes a memory from it on your Mac."
                 + (ModelStore.ready ? "" : " The first time, it also downloads its machine vision models (\(ModelStore.sizeText))."))
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Cancel") { asking = false }.keyboardShortcut(.cancelAction)
                Button("Download and Make Memory") { asking = false; app.startSample(sample) }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
            }
        }
        .padding(18).frame(width: 420)
    }
}

/// “Sample” badge on a sample tile and on memories made from it (not our recording).
struct SampleBadge: View {
    var body: some View {
        Text("Sample").font(.caption.weight(.semibold)).padding(.horizontal, 8).padding(.vertical, 3).background(.regularMaterial, in: Capsule())
    }
}

struct TipsView: View {
    let tips = [("lightbulb", "Switch on the lights", "Bright rooms come out sharp."),
                ("figure.walk", "Walk slowly", "Small steps, turn gently."),
                ("arrow.triangle.2.circlepath", "Go all the way around", "Film every wall, corner and doorway from about 1 m."),
                ("camera.aperture", "Use the 0.5× lens", "It sees more of the room at once.")]
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("How to record a good video").font(.headline)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(tips, id: \.1) { t in
                    HStack(alignment: .top, spacing: 12) {
                        Image(systemName: t.0).font(.title2).foregroundStyle(.tint).frame(width: 30)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(t.1).font(.subheadline.weight(.semibold))
                            Text(t.2).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(12).frame(maxWidth: .infinity, minHeight: 78, alignment: .topLeading)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.08)))
                }
            }
        }
    }
}

struct PlacesGrid: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var job: Job
    @State var toDelete: Place? = nil
    @State var renaming: Place? = nil
    @State var newName = ""
    @EnvironmentObject var peer: PeerReceiver
    @State var hovered: String? = nil                                         // tile under the mouse: highlight and the “…” menu
    @State var adding = false                                                 // source choice after clicking the “+” tile
    @State var showTips = false
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Memories").font(.title2.weight(.semibold))
                if !app.places.isEmpty { Text("\(app.places.count)").font(.title3).foregroundStyle(.tertiary) }
                Spacer()
                HomeView.tipsButton($showTips)
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 230, maximum: 320), spacing: 22)], alignment: .leading, spacing: 26) {
                // receiving on: the “+” tile waits for the iPhone until the user clicks it again (then receiving turns off)
                Button {
                    if peer.denied { PeerReceiver.openSettings() }                     // no local network permission: go to Settings
                    else if peer.on { if peer.incoming == nil { app.receive(false) } } else { adding = true }
                } label: {
                    NewCard(hovered: hovered == NewCard.id, waiting: peer.on, problem: peer.problem, denied: peer.denied)
                }.buttonStyle(.plain).help(peer.denied ? PeerReceiver.deniedText : peer.on ? "Click to stop receiving from your iPhone" : "")
                    .onHover { h in if h { hovered = NewCard.id } else if hovered == NewCard.id { hovered = nil } }
                    .overlay(alignment: .topTrailing) {                                // no permission: cancel receiving (the tile goes back to “+”)
                        if peer.denied { Button("Cancel") { app.receive(false) }.controlSize(.small).padding(8) }
                    }
                    .popover(isPresented: $adding, arrowEdge: .bottom) { sources }
                if let i = peer.incoming, !app.places.contains(where: { $0.dir.lastPathComponent == i.session }) { IncomingCard(incoming: i).transition(.opacity) }
                ForEach(app.places) { p in
                    let busy = job.running && job.isFor(p)
                    let fresh = p.file == nil && app.fresh.contains(p.dir.lastPathComponent)
                    let queued = app.isQueued(p)
                    Button { app.open(p) } label: { PlaceCard(place: p, busy: busy, hovered: hovered == p.id, fresh: fresh, queued: queued) }.buttonStyle(.plain)
                        .contextMenu { menu(p) }
                        .overlay(alignment: .top) {                                    // the next step for a memory never run: “Start”, or the queue while another runs
                            if p.notStarted && !busy && !queued {
                                Color.clear.aspectRatio(4 / 3, contentMode: .fit).overlay(alignment: .bottomTrailing) {
                                    Button { app.resume(p) } label: {
                                        Label(job.running ? "Add to Queue" : "Start", systemImage: job.running ? "text.badge.plus" : "play.fill")
                                    }
                                    .buttonStyle(.borderedProminent).buttonBorderShape(.capsule).controlSize(.small).padding(8)
                                    .help(job.running ? "Starts by itself when the memory being created now is done" : "Turn this recording into a 3D memory")
                                }
                            }
                        }
                        .overlay(alignment: .topTrailing) {
                            if hovered == p.id && !busy {
                                Menu { menu(p) } label: { Image(systemName: "ellipsis").font(.body.weight(.bold)).frame(width: 26, height: 26) }
                                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                                    .background(.regularMaterial, in: Circle()).padding(8)
                            }
                        }
                        .onHover { h in if h { hovered = p.id } else if hovered == p.id { hovered = nil } }
                        .modifier(Arrival(animate: fresh && !app.announced.contains(p.dir.lastPathComponent)) { app.announced.insert(p.dir.lastPathComponent) })
                        .transition(.asymmetric(insertion: .identity, removal: .scale(scale: 0.9).combined(with: .opacity)))
                }
                // at the end: downloadable Zip-NeRF samples - always (also next to the user's own memories), except those already added or deleted by the user
                // (“Delete…” on the sample tile)
                let added = Set(app.places.compactMap { $0.sample?.id })
                ForEach(Samples.all.filter { !added.contains($0.id) && !app.hiddenSamples.contains($0.id) }) { SampleCard(sample: $0) }
            }
            // tiles added, received or removed: the new one fades in and the others slide to their places
            .animation(.spring(duration: 0.4), value: app.places.map(\.id) + [peer.incoming?.session ?? ""])
        }
        .alert("Rename Memory", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Rename") { if let p = renaming { app.rename(p, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
        .confirmationDialog("Move “\(toDelete?.title ?? "")” to the Trash?", isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } })) {
            Button("Move to Trash", role: .destructive) { if let p = toDelete { app.trash(p) }; toDelete = nil }
        } message: { Text("You can get it back from the Trash.") }
    }

    /// Two sources for a new memory (the “+” tile).
    var sources: some View {
        VStack(alignment: .leading, spacing: 4) {
            source("From your iPhone", "Record a room with the Memorooms app and send it here", "iphone.radiowaves.left.and.right") { app.receive(true) }
            source("From a file…", "A video of a room, a folder of photos taken in order, or a recording shared from the iPhone", "film") { if let u = pickVideo() { app.add(u) } }
        }
        .padding(8).frame(width: 340)
    }

    func source(_ title: String, _ detail: String, _ symbol: String, _ act: @escaping () -> Void) -> some View {
        Button { adding = false; act() } label: {
            HStack(spacing: 12) {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint).frame(width: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.body.weight(.semibold))
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(10).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder func menu(_ p: Place) -> some View {
        if app.isQueued(p) { Button("Remove from Queue") { app.dequeue(p) }; Divider() }
        Button("Rename…") { newName = p.title; renaming = p }
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([p.file ?? p.dir]) }
        Divider()
        Button("Delete…", role: .destructive) { toDelete = p }.disabled(job.running && job.isFor(p))
    }
}

/// Arrival of a new tile: it grows into its slot with a bounce, once (`done` records that it played; a tile scrolled back in appears as is).
struct Arrival: ViewModifier {
    let done: () -> Void
    @State var hidden: Bool
    init(animate: Bool, done: @escaping () -> Void) { self.done = done; _hidden = State(initialValue: animate) }
    func body(content: Content) -> some View {
        content.scaleEffect(hidden ? 0.6 : 1).opacity(hidden ? 0 : 1)
            .onAppear {
                guard hidden else { return }
                done()
                withAnimation(.spring(duration: 0.6, bounce: 0.35).delay(0.2)) { hidden = false }   // after the other tiles have moved aside
            }
    }
}

/// First grid tile: new memory (from the iPhone or from a video / photo directory).
struct NewCard: View {
    static let id = "+"
    var hovered = false
    var waiting = false                                                       // receiving on: “Ready for your iPhone”
    var problem: String? = nil
    var denied = false                                                        // no local network permission: clicking opens Settings
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.accentColor.opacity(hovered || waiting ? 0.10 : 0.05).aspectRatio(4 / 3, contentMode: .fit)
                .overlay {
                    if waiting {
                        VStack(spacing: 10) {
                            Image(systemName: problem == nil ? "iphone.radiowaves.left.and.right" : "exclamationmark.triangle").font(.system(size: 34, weight: .light))
                                .foregroundStyle(.tint).symbolEffect(.variableColor.iterative, isActive: problem == nil)
                            Text(denied ? "Turn on Memorooms in\nPrivacy & Security › Local Network" : problem ?? "Open Memorooms on your iPhone\nand tap Send")
                                .font(.caption).multilineTextAlignment(.center).foregroundStyle(.secondary)
                            Text(denied ? "Click to open Privacy & Security" : "Click to stop").font(.caption2).foregroundStyle(denied ? .secondary : .tertiary).opacity(hovered || denied ? 1 : 0)
                        }.padding(12)
                    } else { Image(systemName: "plus").font(.system(size: 40, weight: .light)).foregroundStyle(.tint) }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.accentColor.opacity(hovered ? 0.6 : 0.35), style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])))
            VStack(alignment: .leading, spacing: 4) {
                Text(denied ? "Allow local network access" : waiting ? "Ready for your iPhone" : "New memory").font(.body.weight(.semibold))
                Text(waiting ? "This Mac shows up as “\(Host.current().localizedName ?? "Mac")”" : "From your iPhone, a video or photos").font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
    }
}

/// Memory being received from the iPhone (before place.json and the regular tile exist).
struct IncomingCard: View {
    let incoming: PeerReceiver.Incoming
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)
                .overlay {
                    VStack(spacing: 14) {
                        Image(systemName: "iphone.and.arrow.forward").font(.system(size: 34, weight: .light)).foregroundStyle(.tint)
                            .symbolEffect(.pulse)
                        if let f = incoming.fraction { ProgressView(value: f).frame(width: 140) } else { ProgressView().controlSize(.small) }
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.08), lineWidth: 1))
            VStack(alignment: .leading, spacing: 4) {
                Text(incoming.session).font(.body.weight(.semibold)).lineLimit(1)
                HStack(spacing: 6) {
                    Circle().fill(Color.accentColor).frame(width: 7, height: 7)
                    Text(incoming.fraction.map { "Receiving from iPhone… \(Int($0 * 100)) %" } ?? "Receiving from iPhone…")
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct PlaceCard: View {
    let place: Place
    let busy: Bool
    var hovered = false
    var fresh = false                                                         // just added and not opened yet: accent border and “New”
    var queued = false                                                        // waiting for its turn (AppModel.queue)
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)            // size from the grid column, the image only fills it
                .overlay {
                    if let im = NSImage(contentsOf: place.thumb) { Image(nsImage: im).resizable().scaledToFill() }
                    else { Image(systemName: place.supported ? "photo" : "questionmark.square.dashed").font(.largeTitle).foregroundStyle(.tertiary) }
                }
                .overlay(alignment: .topLeading) { if place.isSample { SampleBadge().padding(8).help(Samples.notOurs) } }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(fresh ? Color.accentColor : Color.primary.opacity(hovered ? 0.25 : 0.08), lineWidth: fresh ? 2 : 1))
                .shadow(color: .black.opacity(hovered ? 0.18 : 0.08), radius: hovered ? 10 : 4, y: hovered ? 4 : 2)
            VStack(alignment: .leading, spacing: 4) {
                Text(place.title).font(.body.weight(.semibold)).lineLimit(1)
                HStack(spacing: 6) {
                    let status = self.status
                    Circle().fill(status.color).frame(width: 7, height: 7)
                    Text(status.text)
                    Text("·")
                    Text(place.created.formatted(date: .abbreviated, time: .omitted))
                        .help(place.generated.map { "Recorded \(place.created.formatted(date: .long, time: .shortened)) · Created \($0.formatted(date: .long, time: .shortened))" } ?? "")
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
    }

    /// Status dot color and text under the title.
    var status: (color: Color, text: String) {
        if busy { return (.orange, "Working…") }
        if queued { return (.orange.opacity(0.5), "Queued") }
        if !place.supported { return (.red, "Not supported") }
        if place.done { return (.green, "Ready") }
        if !place.notStarted { return (.secondary, "Not finished") }
        return fresh ? (.accentColor, "New") : (.secondary, "Not started")
    }
}
