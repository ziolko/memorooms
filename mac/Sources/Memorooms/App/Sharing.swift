// Sharing a memory as a public link (the sharing service: ../server, memorooms.app): the account (Sign in with Apple), uploading a
// copy of the memory's SOG file (SOG.shareCopy: no private metadata) and its link preview picture straight to the service's storage, the memory's links (shared.json in its working folder, so the
// memory view shows them and can stop them), logging out.
//   Account: Sign in with Apple once (the system sheet; no name or e-mail asked), the service checks Apple's identity token and
//   returns its own token, kept in the Keychain and sent with every upload. Apple's user id is kept too: when the user stops using
//   Sign in with Apple for this app (System Settings) the token is dropped (credentialState / credentialRevokedNotification).
//   Logging out ends the sign-in here and on the service; the last sign-in of an account takes the account record with it there
//   (Apple's access stays - revoking it makes Apple e-mail the user) - shared links keep working until they expire. Deleting the
//   account (asked when signing out) deletes it on the service with every memory it shared, and revokes Apple's access.
//   Development (an app signed without a provisioning profile can't use Sign in with Apple): the defaults ShareServer (another
//   service, e.g. http://127.0.0.1:8787 from `npm run dev`) and ShareDevSecret + ShareDevDevice (the service's DEV_SECRET) replace
//   the account - e.g. `defaults write com.memorooms.ios ShareDevSecret <secret>` (sandboxed: the container's defaults).
import AppKit
import AuthenticationServices
import Foundation
import Security

/// A shared link: what the service returned for an upload. It belongs to the account that shared it (stopping it needs that sign-in).
struct SharedLink: Codable, Equatable {
    let id: String, url: String, expires: Int
    var expiryDate: Date { Date(timeIntervalSince1970: TimeInterval(expires)) }
}

@MainActor final class Sharing: ObservableObject {
    static let shared = Sharing()
    /// Can upload: signed in with Apple, or the development stand-in.
    @Published private(set) var signedIn = false
    /// Apple's part of signing in is done, the service's is not yet (the panel shows that instead of the Sign in button).
    @Published private(set) var signingIn = false
    /// Signed in with Apple: there is a sign-in to log out of.
    var hasAccount: Bool { Keychain.read() != nil }

    enum Failure: LocalizedError {
        case signInCancelled, signInFailed(String), notSignedIn, tooMany(retryAfter: Int), busy(retryAfter: Int), tooLarge, closed, blocked, server(Int, String)
        var errorDescription: String? {
            switch self {
            case .signInCancelled: "Sign in with Apple was cancelled."
            case .signInFailed(let why): "Sign in with Apple didn't work: \(why)"
            case .notSignedIn: "Sign in with Apple to share."
            case .tooMany(let s): "To keep sharing free, you can share only a few memories an hour. Try again in \(Sharing.minutes(s))."
            case .busy(let s): "Many people are sharing right now, so new links are paused for a while. Try again in \(Sharing.minutes(s))."
            case .tooLarge: "This memory is too large to share."
            case .closed: "Sharing is paused for now. Please try again later."
            case .blocked: "This account can't share memories."
            case .server(let status, let message): "The sharing service answered \(status): \(message)"
            }
        }
        /// One of the free sharing's limits (the panel then asks what more would be worth: a paid plan's research).
        var isLimit: Bool { switch self { case .tooMany, .busy, .tooLarge: true; default: false } }
    }
    nonisolated static func minutes(_ seconds: Int) -> String { seconds < 90 ? "a minute" : "\((seconds + 59) / 60) minutes" }

    private let defaults = UserDefaults.standard
    var server: URL { URL(string: defaults.string(forKey: "ShareServer") ?? "") ?? URL(string: "https://memorooms.app")! }
    private var devSecret: String? { defaults.string(forKey: "ShareDevSecret").flatMap { $0.isEmpty ? nil : $0 } }
    private var revokedObserver: NSObjectProtocol?

    private init() {
        signedIn = Keychain.read()?.token != nil || devSecret != nil
        revokedObserver = NotificationCenter.default.addObserver(forName: ASAuthorizationAppleIDProvider.credentialRevokedNotification,
                                                                 object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { Sharing.shared.forget() }
        }
        Task { await checkCredential() }
    }

    /// Drops the sign-in when Apple says the user no longer uses Sign in with Apple for this app.
    func checkCredential() async {
        guard let user = Keychain.read()?.appleUser else { return }
        let state = await withCheckedContinuation { (done: CheckedContinuation<ASAuthorizationAppleIDProvider.CredentialState, Never>) in
            ASAuthorizationAppleIDProvider().getCredentialState(forUserID: user) { state, _ in done.resume(returning: state) }
        }
        if state == .revoked || state == .notFound { forget() }
    }

    private func forget() { Keychain.delete(); signedIn = devSecret != nil }

    // MARK: account

    /// Sign in with Apple (the system sheet over `window`) and the service's token; nothing when already signed in.
    func signIn(over window: NSWindow?) async throws {
        if Keychain.read() != nil || devSecret != nil { signedIn = true; return }
        let request = ASAuthorizationAppleIDProvider().createRequest()
        request.requestedScopes = []                                                // no name, no e-mail
        try await signIn(with: try await AppleSignIn(window: window).run(request))
    }

    /// The service's sign-in for a Sign in with Apple credential (from signIn(over:) or the Sign in with Apple button).
    func signIn(with credential: ASAuthorizationAppleIDCredential) async throws {
        guard let identity = credential.identityToken.flatMap({ String(data: $0, encoding: .utf8) }),
              let code = credential.authorizationCode.flatMap({ String(data: $0, encoding: .utf8) }) else {
            throw Failure.signInFailed("Apple returned no token.")
        }
        signingIn = true
        defer { signingIn = false }
        var post = URLRequest(url: server.appendingPathComponent("auth/apple"))
        post.httpMethod = "POST"
        post.setValue("application/json", forHTTPHeaderField: "Content-Type")
        post.httpBody = try JSONEncoder().encode(["identityToken": identity, "authorizationCode": code])
        let (data, response) = try await URLSession.shared.data(for: post)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status == 403 { throw Failure.blocked }
        guard status == 200, let token = (try? JSONDecoder().decode([String: String].self, from: data))?["token"] else {
            throw Failure.signInFailed(Self.message(data, status))
        }
        Keychain.write(.init(token: token, appleUser: credential.user))
        signedIn = true
    }

    /// Logs out: here at once, and on the service (the sign-in stops working there; without another one the account goes with it).
    /// Shared links keep working until they expire.
    func logOut() async {
        guard let token = Keychain.read()?.token else { forget(); return }
        forget()
        var request = URLRequest(url: server.appendingPathComponent("session"))
        request.httpMethod = "DELETE"
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        _ = try? await URLSession.shared.data(for: request)                       // offline: the sign-in is gone here anyway
    }

    /// Deletes the account on the service: its sign-ins, every memory it shared (the links stop working) and Apple's access for the
    /// app. Then signed out here. A sign-in the service no longer knows: signed out, Failure.notSignedIn (sign in again to delete).
    func deleteAccount() async throws {
        var request = URLRequest(url: server.appendingPathComponent("account"))
        request.httpMethod = "DELETE"
        guard let token = Keychain.read()?.token else { throw Failure.notSignedIn }
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status == 401 { forget(); throw Failure.notSignedIn }
        guard status == 204 else { throw Failure.server(status, Self.message(data, status)) }
        forget()
    }

    // MARK: links

    /// Whether a memory's splat can be shared: a .sog made by Memorooms (the service takes only the app's layout).
    static func canShare(_ place: Place) -> Bool { place.supported && place.file?.pathExtension.lowercased() == "sog" }

    /// Shares a memory: signed in (the Sign in with Apple sheet over `window` the first time), a copy without private metadata
    /// uploaded (`progress`: 0...1 of the file's upload; then the service checks it), the picture for link previews (`preview`: a JPEG, if any; a preview without an image
    /// when that fails), the link kept with the memory (`dir`: its working folder).
    func share(splat: String, title: String, preview: Data?, dir: URL, over window: NSWindow?, progress: @escaping @MainActor (Double) -> Void) async throws -> SharedLink {
        try await signIn(over: window)
        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("share-\(UUID().uuidString).sog")
        defer { try? FileManager.default.removeItem(at: copy) }
        try await Task.detached { try SOG.shareCopy(splat, title: title, to: copy) }.value
        let link = try await upload(copy, preview: preview, progress: progress)
        Self.saveLinks(Self.links(dir) + [link], dir: dir)
        return link
    }

    /// An image file as a new JPEG for link previews (the `share` command's picture): at most 1200 px, without the original's
    /// metadata (EXIF: camera, time, place); nil when it can't be read.
    nonisolated static func previewJPEG(_ thumb: URL) -> Data? {
        guard let source = CGImageSourceCreateWithURL(thumb as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceThumbnailMaxPixelSize: 1200, kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary) else { return nil }
        let out = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(out, "public.jpeg" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.82] as CFDictionary)
        return CGImageDestinationFinalize(destination) && out.length < 500_000 ? out as Data : nil
    }

    /// Stops a memory's link: deleted on the service (for everyone) and from the memory. Needs the account that shared it: signed out,
    /// the Sign in with Apple sheet over `window` first.
    func stopSharing(_ link: SharedLink, dir: URL, over window: NSWindow?) async throws {
        try await signIn(over: window)
        try await delete(link)
        Self.saveLinks(Self.links(dir).filter { $0.id != link.id }, dir: dir)
    }

    /// The memory's links that haven't expired yet (shared.json in its working folder).
    static func links(_ dir: URL) -> [SharedLink] {
        let now = Int(Date().timeIntervalSince1970)
        return ((try? Data(contentsOf: dir.appendingPathComponent("shared.json"))).flatMap { try? JSONDecoder().decode([SharedLink].self, from: $0) } ?? [])
            .filter { $0.expires > now }
    }
    static func saveLinks(_ links: [SharedLink], dir: URL) {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? JSONEncoder().encode(links).write(to: dir.appendingPathComponent("shared.json"), options: .atomic)
    }
    /// Forgets a link that is gone on the service (stopped elsewhere, or made room for newer ones).
    static func forget(_ link: SharedLink, dir: URL) { saveLinks(links(dir).filter { $0.id != link.id }, dir: dir) }

    /// Whether the service still has the link: true / false, nil when it can't be asked (offline).
    func isLive(_ link: SharedLink) async -> Bool? {
        guard let url = URL(string: link.url) else { return nil }
        var request = URLRequest(url: url)                                          // the link's page: 404 once it is gone or expired
        request.httpMethod = "HEAD"
        guard let (_, response) = try? await URLSession.shared.data(for: request), let status = (response as? HTTPURLResponse)?.statusCode else { return nil }
        return status == 200 ? true : status == 404 ? false : nil
    }

    /// Uploads a SOG file written for sharing (the app's layout - the service takes nothing else) and the link preview's picture
    /// (a JPEG, if any); the link to them. The service gives URLs that upload straight to its storage (exactly these sizes, signed -
    /// the files don't pass through the service), then checks the files and makes the link. `progress`: 0...1 of the file's upload.
    func upload(_ file: URL, preview: Data?, progress: @escaping @MainActor (Double) -> Void = { _ in }) async throws -> SharedLink {
        let size = (try FileManager.default.attributesOfItem(atPath: file.path)[.size] as? NSNumber)?.intValue ?? 0
        var start = URLRequest(url: server.appendingPathComponent("upload"))
        start.httpMethod = "POST"
        start.setValue("application/json", forHTTPHeaderField: "Content-Type")
        try authorize(&start)
        start.httpBody = try JSONEncoder().encode(["size": size, "thumbSize": preview?.count ?? 0])
        struct Upload: Decodable { let id: String, file: String, thumb: String? }
        let urls = try JSONDecoder().decode(Upload.self, from: try await answer(start, expecting: 200))

        guard let fileUrl = URL(string: urls.file) else { throw Failure.server(0, "bad upload URL") }
        var put = URLRequest(url: fileUrl)
        put.httpMethod = "PUT"
        let (_, sent) = try await URLSession.shared.upload(for: put, fromFile: file, delegate: UploadProgress(progress))
        guard (sent as? HTTPURLResponse)?.statusCode == 200 else { throw Failure.server((sent as? HTTPURLResponse)?.statusCode ?? 0, "the upload failed") }
        progress(1)
        if let preview, let thumb = urls.thumb.flatMap(URL.init(string:)) {
            var request = URLRequest(url: thumb)
            request.httpMethod = "PUT"
            let (_, response) = try await URLSession.shared.upload(for: request, from: preview)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw Failure.server((response as? HTTPURLResponse)?.statusCode ?? 0, "the upload failed") }
        }

        var finish = URLRequest(url: server.appendingPathComponent("upload/\(urls.id)"))
        finish.httpMethod = "POST"
        try authorize(&finish)
        return try JSONDecoder().decode(SharedLink.self, from: try await answer(finish, expecting: 201))
    }

    /// A request to the service: its body when the status is `expecting`, else the failure it means.
    private func answer(_ request: URLRequest, expecting: Int) async throws -> Data {
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = response as? HTTPURLResponse, status = http?.statusCode ?? 0
        let retry = Int(http?.value(forHTTPHeaderField: "Retry-After") ?? "") ?? 3600
        switch status {
        case expecting: return data
        case 401: forget(); throw Failure.notSignedIn                               // the sign-in is gone on the service (account deleted elsewhere)
        case 403: throw Failure.blocked
        case 413: throw Failure.tooLarge
        case 429: throw Failure.tooMany(retryAfter: retry)
        case 503: throw Self.message(data, status).contains("not open") ? Failure.closed : Failure.busy(retryAfter: retry)
        default: throw Failure.server(status, Self.message(data, status))
        }
    }

    /// Stops a link working (for everyone). A link already gone (deleted, expired) counts as done.
    func delete(_ link: SharedLink) async throws {
        var request = URLRequest(url: server.appendingPathComponent("s/\(link.id)"))
        request.httpMethod = "DELETE"
        try authorize(&request)
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status == 401 { forget(); throw Failure.notSignedIn }
        guard status == 204 || status == 404 else { throw Failure.server(status, Self.message(data, status)) }
    }

    /// The request as the signed-in account (or the development stand-in).
    private func authorize(_ request: inout URLRequest) throws {
        if let token = Keychain.read()?.token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        } else if let secret = devSecret {
            request.setValue(secret, forHTTPHeaderField: "X-Memorooms-Dev")
            request.setValue(defaults.string(forKey: "ShareDevDevice") ?? "mac", forHTTPHeaderField: "X-Memorooms-Device")
        } else {
            throw Failure.notSignedIn
        }
    }

    private static func message(_ data: Data, _ status: Int) -> String {
        (try? JSONDecoder().decode([String: String].self, from: data))?["error"] ?? HTTPURLResponse.localizedString(forStatusCode: status)
    }
}

/// Progress of an upload (bytes sent / all), reported on the main actor.
private final class UploadProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    let report: @MainActor (Double) -> Void
    init(_ report: @escaping @MainActor (Double) -> Void) { self.report = report }
    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64, totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        guard totalBytesExpectedToSend > 0 else { return }
        let fraction = Double(totalBytesSent) / Double(totalBytesExpectedToSend), report = self.report
        Task { @MainActor in report(fraction) }
    }
}

/// One Sign in with Apple request: the system sheet over the window, the credential when the user continues.
private final class AppleSignIn: NSObject, ASAuthorizationControllerDelegate, ASAuthorizationControllerPresentationContextProviding {
    private let window: NSWindow?
    private var done: CheckedContinuation<ASAuthorizationAppleIDCredential, Error>?
    init(window: NSWindow?) { self.window = window }

    @MainActor func run(_ request: ASAuthorizationAppleIDRequest) async throws -> ASAuthorizationAppleIDCredential {
        try await withCheckedThrowingContinuation { continuation in
            done = continuation
            let controller = ASAuthorizationController(authorizationRequests: [request])
            controller.delegate = self; controller.presentationContextProvider = self
            controller.performRequests()
        }                                                                           // `self` lives until the continuation resumes
    }
    func presentationAnchor(for controller: ASAuthorizationController) -> ASPresentationAnchor {
        MainActor.assumeIsolated { window ?? NSApp.keyWindow ?? NSApp.windows.first ?? NSWindow() }
    }
    func authorizationController(controller: ASAuthorizationController, didCompleteWithAuthorization authorization: ASAuthorization) {
        if let credential = authorization.credential as? ASAuthorizationAppleIDCredential { done?.resume(returning: credential) }
        else { done?.resume(throwing: Sharing.Failure.signInFailed("Unexpected credential.")) }
        done = nil
    }
    func authorizationController(controller: ASAuthorizationController, didCompleteWithError error: Error) {
        let cancelled = (error as? ASAuthorizationError)?.code == .canceled
        done?.resume(throwing: cancelled ? Sharing.Failure.signInCancelled : Sharing.Failure.signInFailed(error.localizedDescription))
        done = nil
    }
}

/// The sign-in in the Keychain (one generic password item): the service's token and Apple's user id.
private enum Keychain {
    struct Item: Codable { let token: String, appleUser: String }
    static let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: "app.memorooms.sharing",
                                       kSecAttrAccount as String: "account"]
    static func read() -> Item? {
        var q = query; q[kSecReturnData as String] = true; q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return try? JSONDecoder().decode(Item.self, from: data)
    }
    static func write(_ item: Item) {
        guard let data = try? JSONEncoder().encode(item) else { return }
        delete()
        var q = query; q[kSecValueData as String] = data; q[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
        SecItemAdd(q as CFDictionary, nil)
    }
    static func delete() { SecItemDelete(query as CFDictionary) }
}
