// Home screen: the grid of memories, samples and the new memory tile.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Main screen: full-width grid of places (samples at the end, SampleCard); a video, photo folder or .memorooms file can be dropped anywhere on the window.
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

    /// Always a grid of tiles (no separate welcome screen; samples at the end).
    var content: some View { PlacesGrid().padding(.horizontal, 32).padding(.top, 8).padding(.bottom, 28) }   // top: right below the title bar
}

/// Downloadable Zip-NeRF sample: thumbnail with a “Sample” badge; clicking opens a dialog saying where the video comes from (not our recording),
/// with its size and time, then the download and regular processing (AppModel.startSample).
struct SampleCard: View {
    @EnvironmentObject var app: AppModel
    let sample: Samples.Item
    var source: Samples.Source { Samples.source(sample.id) }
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
                    Text(source.caption).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(source.notOurs)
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
            Text(source.notOurs).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 14) {
                Link(source.projectName, destination: source.projectURL)
                Link("\(source.license) license", destination: source.licenseURL)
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

/// “New” badge on a memory never started (its “Start” / “Add to Existing Memory” are on its own screen).
struct NewBadge: View {
    var body: some View {
        Text("New").font(.caption.weight(.semibold)).foregroundStyle(.white).padding(.horizontal, 8).padding(.vertical, 3).background(Color.accentColor, in: Capsule())
    }
}

/// Link badge on a memory shared with a link that still works (its Share panel: the link, Stop Sharing).
struct SharedBadge: View {
    var body: some View {
        Image(systemName: "link").font(.caption.weight(.semibold)).padding(6).background(.regularMaterial, in: Circle())
    }
}

/// “Sample” badge on a sample tile and on memories made from it (not our recording).
struct SampleBadge: View {
    var body: some View {
        Text("Sample").font(.caption.weight(.semibold)).padding(.horizontal, 8).padding(.vertical, 3).background(.regularMaterial, in: Capsule())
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
    var filter: String {                                                      // the list narrowed to names containing it (AppModel.homeFilter)
        get { app.homeFilter }
        nonmutating set { app.homeFilter = newValue }
    }
    @FocusState var filterFocused: Bool                                       // always, on the home screen: typing filters at once
    static let columns = [GridItem(.adaptive(minimum: 230, maximum: 320), spacing: 22)]
    var filtering: Bool { !filter.trimmingCharacters(in: .whitespaces).isEmpty }
    var dialogOpen: Bool { renaming != nil || toDelete != nil || adding }     // its text field (Rename) keeps the focus
    func matches(_ title: String) -> Bool {
        !filtering || Self.plain(title).contains(Self.plain(filter.trimmingCharacters(in: .whitespaces)))
    }
    /// For matching without accents and case: “Łazienka” and “lazienka” alike. Folding removes marks (ą, ó, ż…); letters that are
    /// their own letters, not a letter with a mark (ł, ø, đ, ß, æ…), are spelled with plain ones.
    static func plain(_ s: String) -> String {
        let folded = s.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
        var out = ""
        for ch in folded {
            switch ch {
            case "ł": out += "l"
            case "ø": out += "o"
            case "đ", "ð": out += "d"
            case "ħ": out += "h"
            case "ı": out += "i"
            case "ß": out += "ss"
            case "æ": out += "ae"
            case "œ": out += "oe"
            case "þ": out += "th"
            default: out.append(ch)
            }
        }
        return out
    }
    var body: some View {
        let shown = app.places.filter { matches($0.title) }
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .center, spacing: 8) {
                Text("Memories").font(.title2.weight(.semibold))
                if !app.places.isEmpty {
                    Text(filtering ? "\(shown.count) of \(app.places.count)" : "\(app.places.count)").font(.title3).foregroundStyle(.tertiary)
                }
                Spacer()
                if !app.places.isEmpty { filterField }
            }
            memories(shown)
            if filtering && shown.isEmpty {
                Text("No memories named like “\(filter)”").foregroundStyle(.secondary).frame(maxWidth: .infinity).padding(.top, 40)
            }
        }
        .alert("Rename Memory", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Rename") { if let p = renaming { app.rename(p, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
        .confirmationDialog("Move “\(toDelete?.title ?? "")” to the Trash?", isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } })) {
            Button("Move to Trash", role: .destructive) { if let p = toDelete { app.trash(p) }; toDelete = nil }
        } message: { Text("With its recordings. You can get it back from the Trash.") }
    }

    /// The “+” tile (from the iPhone or a file), a memory being received, the memories, then the downloadable Zip-NeRF samples.
    /// Filter field: tiles whose name contains the text (case and accents ignored); Escape or ✕ clears it.
    var filterField: some View {
        HStack(spacing: 6) {
            Image(systemName: "line.3.horizontal.decrease").foregroundStyle(.secondary)
            TextField("Filter by name", text: $app.homeFilter).textFieldStyle(.plain).frame(width: 170)
                .focused($filterFocused)
                .onExitCommand { filter = "" }
                .onAppear { DispatchQueue.main.async { filterFocused = true } }
                .onChange(of: filterFocused) { _, now in                     // focus taken away by a click: back to the field, but not from an open dialog
                    if !now && !dialogOpen { DispatchQueue.main.async { filterFocused = true } }
                }
                .onChange(of: dialogOpen) { _, open in                         // a dialog closed: back to the field
                    if !open { DispatchQueue.main.async { filterFocused = true } }
                }
            if !filter.isEmpty {
                Button { filter = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }.buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 5)
        .background(Color.primary.opacity(0.06), in: Capsule())
    }

    /// While filtering: only the matching memories and samples (no “+” tile, no tile being received).
    func memories(_ shown: [Place]) -> some View {
        LazyVGrid(columns: Self.columns, alignment: .leading, spacing: 26) {
            // receiving on: the “+” tile waits for the iPhone until the user clicks it again (then receiving turns off)
            if !filtering { newTile }
            if !filtering, let i = peer.incoming, !app.places.contains(where: { $0.title == i.session }) { IncomingCard(incoming: i).transition(.opacity) }
            ForEach(shown) { p in tile(p) }
            // at the end: downloadable Zip-NeRF samples - always (also next to the user's own memories), except those already added or deleted by the user
            // (“Delete…” on the sample tile)
            let added = Set(app.places.compactMap { $0.sample?.id })
            ForEach(Samples.all.filter { !added.contains($0.id) && !app.hiddenSamples.contains($0.id) && matches($0.title) }) { SampleCard(sample: $0) }
        }
        // tiles added, received or removed: the new one fades in and the others slide to their places
        .animation(.spring(duration: 0.4), value: shown.map(\.id) + [peer.incoming?.session ?? ""])
    }

    var newTile: some View {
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
    }

    func tile(_ p: Place) -> some View {
                let busy = job.running && job.isFor(p)
                let queued = app.isQueued(p)
                let fresh = p.file == nil && app.fresh.contains(p.package?.lastPathComponent ?? "")
                return Button { app.open(p) } label: { PlaceCard(place: p, busy: busy, hovered: hovered == p.id, fresh: fresh, queued: queued) }.buttonStyle(.plain)
                    .contextMenu { menu(p) }
                    .overlay(alignment: .topTrailing) {
                        if hovered == p.id && !busy {
                            Menu { menu(p) } label: { Image(systemName: "ellipsis").font(.body.weight(.bold)).frame(width: 26, height: 26) }
                                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                                .background(.regularMaterial, in: Circle()).padding(8)
                        }
                    }
                    .onHover { h in if h { hovered = p.id } else if hovered == p.id { hovered = nil } }
                    .modifier(Arrival(animate: fresh && !app.announced.contains(p.id)) { app.announced.insert(p.id) })
                    .transition(.asymmetric(insertion: .identity, removal: .scale(scale: 0.9).combined(with: .opacity)))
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
        Button("Show in Finder") { p.showInFinder() }
        Button("Share as a File…") { WebPage.saveAs(p, over: NSApp.mainWindow) }.disabled(!Sharing.canShare(p))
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
                Text(denied ? "Allow local network access" : waiting ? "Ready for your iPhone" : "New memory").font(.body.weight(.semibold)).lineLimit(1)
                Text(waiting ? "This Mac shows up as “\(Host.current().localizedName ?? "Mac")”" : "From your iPhone, a video or photos").font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
    }
}

/// Memory being received from the iPhone (before its regular tile exists).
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
                .overlay(alignment: .topLeading) {
                    if place.isSample { SampleBadge().padding(8).help(place.sample.map { Samples.source($0.id).notOurs } ?? place.credit ?? "") }
                    else if place.notStarted && !busy && !queued { NewBadge().padding(8).help("Not made yet: open it to start it or add it to another memory") }
                }
                .overlay(alignment: .bottomLeading) {                         // shared with a link that still works (Sharing.swift)
                    if let link = Sharing.links(place.dir).last {
                        SharedBadge().padding(8).help("Shared with a link until \(link.expiryDate.formatted(date: .abbreviated, time: .shortened))")
                    }
                }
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
        let recordings = place.recordings.count > 1 ? " · \(place.recordings.count) recordings" : ""
        if busy { return (.orange, (place.remaking ? "Adding recordings…" : "Working…")) }
        if queued { return (.orange.opacity(0.5), "Queued") }
        if !place.supported { return (.red, "Not supported") }
        if place.remaking {
            return (.secondary, FileManager.default.fileExists(atPath: place.files.runLog) ? "Adding recordings: not finished" : "Recordings added: not made yet")
        }
        if place.done { return (.green, "Ready" + recordings) }
        if !place.notStarted { return (.secondary, "Not finished") }
        return fresh ? (.accentColor, "New" + recordings) : (.secondary, "Not started" + recordings)
    }
}


/// “Add to Existing Memory” on a memory never started: its recordings go into another memory (of the same place), which is made again
/// from all its recordings; this one goes to the Trash (AppModel.add). Hidden when there's no memory to add to.
struct AddToExisting: View {
    @EnvironmentObject var app: AppModel
    let place: Place
    @State private var choosing = false
    @State private var target: Place? = nil                                   // chosen: confirmation of what will happen

    var body: some View {
        let targets = app.targets(for: place)
        if !targets.isEmpty {
            Button { choosing = true } label: { Label("Add to Existing Memory", systemImage: "square.and.arrow.down.on.square") }
                .buttonStyle(.bordered).fixedSize()
                .sheet(item: $target) { o in AddConfirm(place: place, target: o) { app.add(place, to: o) } }
                .popover(isPresented: $choosing, arrowEdge: .bottom) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Add “\(place.title)” to:").font(.headline)
                        ScrollView {
                            VStack(alignment: .leading, spacing: 2) {
                                ForEach(targets) { o in
                                    Button { choosing = false; target = o } label: {
                                        Text(o.title).frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
                                    }.buttonStyle(.borderless).padding(.vertical, 3)
                                }
                            }
                        }.frame(maxHeight: 320)
                    }.padding(14).frame(width: 300)
                }
                .help("Use this recording to fill in another memory of the same place: it is copied into that memory, which can then be made again from all its recordings, and this one goes to the Trash.")
        }
    }
}

/// What “Add to Existing Memory” does, as a picture: this recording's tile flows into the other memory's tile (its recording count
/// grows), then that memory is made again when the user starts it; this one goes away.
struct AddConfirm: View {
    let place: Place, target: Place, add: () -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let total = target.recordings.count + place.recordings.count
        VStack(spacing: 22) {
            Text("Add to “\(target.title)”?").font(.title2.weight(.semibold)).multilineTextAlignment(.center)
            HStack(spacing: 14) {
                tile(place, caption: place.recordings.count == 1 ? "1 recording" : "\(place.recordings.count) recordings")
                Image(systemName: "arrow.right.circle.fill").font(.system(size: 30)).foregroundStyle(Color.accentColor)
                tile(target, caption: "\(total) recordings").overlay(alignment: .topTrailing) {
                    Text("+\(place.recordings.count)").font(.callout.weight(.bold)).foregroundStyle(.white)
                        .padding(.horizontal, 9).padding(.vertical, 4).background(Color.accentColor, in: Capsule()).offset(x: 8, y: -8)
                }
            }
            VStack(alignment: .leading, spacing: 10) {
                step("arrow.triangle.2.circlepath.circle.fill", .green, "Click Rebuild in “\(target.title)” when you're ready - until then you see the current version")
                step("trash.circle.fill", .secondary, "“\(place.title)” is moved to the Trash")
            }.font(.callout).frame(maxWidth: 360, alignment: .leading)
            HStack(spacing: 12) {
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Add") { dismiss(); add() }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
            }.controlSize(.large)
        }
        .padding(28).frame(width: 440)
    }

    private func tile(_ p: Place, caption: String) -> some View {
        VStack(spacing: 6) {
            Color.secondary.opacity(0.15).aspectRatio(4 / 3, contentMode: .fit).frame(width: 150)
                .overlay { if let im = NSImage(contentsOf: p.thumb) { Image(nsImage: im).resizable().scaledToFill() } }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.1)))
            Text(p.title).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle).frame(width: 150)
            Text(caption).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func step(_ icon: String, _ color: Color, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: icon).foregroundStyle(color).font(.body)
            Text(text).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}
