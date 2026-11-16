// The app's Dock icon as its status, with no notification permission to ask for: while a memory is being made a progress bar on the icon
// (refreshed every second, redrawn only when it moves by PROGRESS_STEP); when something needs the user while the app is in the
// background (a memory is ready, a recording arrived from the iPhone) a count on the icon and a single bounce. The count stays until
// the app is brought to the front. The count is drawn by the app itself, like the bar: the system badge (NSDockTile.badgeLabel) follows
// the app's notification settings and stays hidden when they do not allow badges.
import AppKit

@MainActor final class DockStatus {
    static let PROGRESS_STEP = 0.005
    private let job: Job
    private var timer: Timer? = nil, waiting = 0
    private var shown: (fraction: Double?, count: Int) = (nil, 0)                  // what the icon shows now
    private var activeObserver: NSObjectProtocol? = nil

    init(job: Job) {
        self.job = job
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.refresh() } }
        activeObserver = NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.waiting = 0; self?.refresh() }
        }
    }

    /// Something finished or arrived while the user is elsewhere: the count on the icon goes up and the icon bounces once.
    func attention() {
        guard !NSApp.isActive else { return }
        waiting += 1; refresh()
        NSApp.requestUserAttention(.informationalRequest)
    }

    /// The icon with the progress bar (while a run is in progress) and the count (while something waits), the plain icon otherwise.
    private func refresh() {
        let fraction = job.running ? job.fraction : nil
        let moved = switch (fraction, shown.fraction) {
            case (nil, nil): false
            case let (f?, s?): abs(f - s) >= DockStatus.PROGRESS_STEP
            default: true
        }
        guard moved || waiting != shown.count else { return }
        shown = (fraction, waiting)
        let tile = NSApp.dockTile
        tile.contentView = fraction == nil && waiting == 0 ? nil : DockIconView(fraction: fraction, count: waiting, frame: NSRect(origin: .zero, size: tile.size))
        tile.display()
    }
}

/// The app icon with a progress bar along its lower part and a red count in its upper right corner, like the system badge.
private final class DockIconView: NSView {
    let fraction: Double?, count: Int
    init(fraction: Double?, count: Int, frame: NSRect) { self.fraction = fraction; self.count = count; super.init(frame: frame) }
    required init?(coder: NSCoder) { fatalError("not used") }

    override func draw(_ dirtyRect: NSRect) {
        NSApp.applicationIconImage?.draw(in: bounds)
        if let fraction {
            let bar = NSRect(x: bounds.width * 0.2, y: bounds.height * 0.2, width: bounds.width * 0.6, height: bounds.height * 0.09)   // inside the icon shape (the image has a transparent margin)
            NSColor.black.withAlphaComponent(0.55).setFill()
            NSBezierPath(roundedRect: bar, xRadius: bar.height / 2, yRadius: bar.height / 2).fill()
            let inset = bar.insetBy(dx: bar.height * 0.18, dy: bar.height * 0.18)
            var filled = inset; filled.size.width = max(inset.height, inset.width * min(max(fraction, 0), 1))
            NSColor.white.setFill()
            NSBezierPath(roundedRect: filled, xRadius: inset.height / 2, yRadius: inset.height / 2).fill()
        }
        if count > 0 {
            let text = count > 99 ? "99+" : "\(count)", height = bounds.height * 0.34
            let font = NSFont.systemFont(ofSize: height * 0.62, weight: .medium)
            let label = NSAttributedString(string: text, attributes: [.font: font, .foregroundColor: NSColor.white])
            let width = max(height, label.size().width + height * 0.5)                  // a circle, a pill for longer numbers
            let badge = NSRect(x: bounds.maxX - width - bounds.width * 0.02, y: bounds.maxY - height - bounds.height * 0.02, width: width, height: height)
            NSColor.systemRed.setFill()
            NSBezierPath(roundedRect: badge, xRadius: height / 2, yRadius: height / 2).fill()
            label.draw(at: NSPoint(x: badge.midX - label.size().width / 2, y: badge.midY - label.size().height / 2))
        }
    }
}
