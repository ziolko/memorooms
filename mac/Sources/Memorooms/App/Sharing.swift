// Sharing a memory as a public link (the sharing service: ../server, memorooms.app): the account (Sign in with Apple), uploading a
// memory's SOG file, deleting a shared link, logging out.
//   Account: Sign in with Apple once (the system sheet; no name or e-mail asked), the service checks Apple's identity token and
//   returns its own token, kept in the Keychain and sent with every upload. Apple's user id is kept too: when the user stops using
//   Sign in with Apple for this app (System Settings) the token is dropped (credentialState / credentialRevokedNotification).
//   Logging out ends the sign-in here and on the service; the last sign-in of an account takes the account with it there (and the
//   app's Apple access) - shared links keep working until they expire.
//   Development (an app signed without a provisioning profile can't use Sign in with Apple): the defaults ShareServer (another
//   service, e.g. http://127.0.0.1:8787 from `npm run dev`) and ShareDevSecret + ShareDevDevice (the service's DEV_SECRET) replace
//   the account - e.g. `defaults write com.memorooms.ios ShareDevSecret <secret>` (sandboxed: the container's defaults).
import AppKit
import AuthenticationServices
import Foundation
import Security

/// A shared link: what the service returned for an upload.
struct SharedLink: Codable, Equatable {
    let id: String, url: String, ownerToken: String, expires: Int
    var expiryDate: Date { Date(timeIntervalSince1970: TimeInterval(expires)) }
}

@MainActor final class Sharing: ObservableObject {
    static let shared = Sharing()
    /// Can upload: signed in with Apple, or the development stand-in.
    @Published private(set) var signedIn = false
    /// Signed in with Apple: there is a sign-in to log out of.
    var hasAccount: Bool { Keychain.read() != nil }

    enum Failure: LocalizedError {
        case signInCancelled, signInFailed(String), notSignedIn, tooMany(retryAfter: Int), busy(retryAfter: Int), closed, blocked, server(Int, String)
        var errorDescription: String? {
            switch self {
            case .signInCancelled: "Sign in with Apple was cancelled."
            case .signInFailed(let why): "Sign in with Apple didn't work: \(why)"
            case .notSignedIn: "Sign in with Apple to share."
            case .tooMany(let s): "You can share a few memories an hour. Try again in \(Sharing.minutes(s))."
            case .busy(let s): "Sharing is busy right now. Try again in \(Sharing.minutes(s))."
            case .closed: "Sharing isn't open yet."
            case .blocked: "This account can't share memories."
            case .server(let status, let message): "The sharing service answered \(status): \(message)"
            }
        }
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
        let credential = try await AppleSignIn(window: window).run(request)
        guard let identity = credential.identityToken.flatMap({ String(data: $0, encoding: .utf8) }),
              let code = credential.authorizationCode.flatMap({ String(data: $0, encoding: .utf8) }) else {
            throw Failure.signInFailed("Apple returned no token.")
        }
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

    // MARK: links

    /// Uploads a SOG file written for sharing (the app's layout - the service takes nothing else); the link to it.
    func upload(_ file: URL) async throws -> SharedLink {
        var request = URLRequest(url: server.appendingPathComponent("upload"))
        request.httpMethod = "POST"
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        if let token = Keychain.read()?.token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        } else if let secret = devSecret {
            request.setValue(secret, forHTTPHeaderField: "X-Memorooms-Dev")
            request.setValue(defaults.string(forKey: "ShareDevDevice") ?? "mac", forHTTPHeaderField: "X-Memorooms-Device")
        } else {
            throw Failure.notSignedIn
        }
        let (data, response) = try await URLSession.shared.upload(for: request, fromFile: file)
        let http = response as? HTTPURLResponse, status = http?.statusCode ?? 0
        let retry = Int(http?.value(forHTTPHeaderField: "Retry-After") ?? "") ?? 3600
        switch status {
        case 201: return try JSONDecoder().decode(SharedLink.self, from: data)
        case 401: forget(); throw Failure.notSignedIn                               // the sign-in is gone on the service (account deleted elsewhere)
        case 403: throw Failure.blocked
        case 429: throw Failure.tooMany(retryAfter: retry)
        case 503: throw Self.message(data, status).contains("not open") ? Failure.closed : Failure.busy(retryAfter: retry)
        default: throw Failure.server(status, Self.message(data, status))
        }
    }

    /// Stops a link working (for everyone). A link already gone (deleted, expired) counts as done.
    func delete(_ link: SharedLink) async throws {
        var request = URLRequest(url: server.appendingPathComponent("s/\(link.id)"))
        request.httpMethod = "DELETE"
        request.setValue("Bearer \(link.ownerToken)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 204 || status == 404 else { throw Failure.server(status, Self.message(data, status)) }
    }

    private static func message(_ data: Data, _ status: Int) -> String {
        (try? JSONDecoder().decode([String: String].self, from: data))?["error"] ?? HTTPURLResponse.localizedString(forStatusCode: status)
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
