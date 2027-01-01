/// Where a work is between being asked for and being done away with. It
/// changes only by `after(_:)`, which has all the ways from one to another:
///
///     blank ─ask→ working ─stop→ stopping
///                    └────end────┴→ waiting ─ask→ working
///                                      └─delete→ deleting ─restore→ waiting
///
/// A work that is deleted is gone, and one that could not start is blank.
enum Phase: Equatable {
    /// Nothing was asked yet.
    case blank
    case working
    /// The agent was told to stop, and has not yet.
    case stopping
    /// The agent is done, or was stopped, and more can be asked.
    case waiting(stopped: Bool)
    /// The core is doing away with it.
    case deleting(stopped: Bool)

    enum Event {
        case ask
        case stop
        /// The agent is at it no longer, whatever the reason.
        case end(stopped: Bool)
        /// There is no copy to work in, so nothing was done.
        case unstarted
        case delete
        /// It could not be deleted.
        case restore
    }

    /// The phase that `event` leads to, or nothing if it has no meaning now.
    func after(_ event: Event) -> Phase? {
        switch (self, event) {
        case (.blank, .ask), (.waiting, .ask): .working
        case (.working, .stop): .stopping
        case (.working, .end(let stopped)), (.stopping, .end(let stopped)): .waiting(stopped: stopped)
        case (.working, .unstarted), (.stopping, .unstarted): .blank
        case (.waiting(let stopped), .delete): .deleting(stopped: stopped)
        case (.deleting(let stopped), .restore): .waiting(stopped: stopped)
        default: nil
        }
    }

    /// Whether the agent is at it, if only to stop.
    var isWorking: Bool { self == .working || self == .stopping }

    /// Whether it is for the user to go on.
    var isWaiting: Bool {
        if case .waiting = self { true } else { false }
    }

    var wasStopped: Bool {
        switch self {
        case .waiting(let stopped), .deleting(let stopped): stopped
        case .blank, .working, .stopping: false
        }
    }
}
