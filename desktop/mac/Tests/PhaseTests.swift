import Foundation
import Testing

@testable import Client
@testable import Dwim

/// A project with one work in it, which changed a file unless it is still
/// at it, and what was sent to the core since.
@MainActor
private final class Project {
    private(set) var sent: [String] = []
    private(set) var works: Works!
    var work: Work { works.all[0] }

    init(working: Bool) {
        works = Works { [weak self] request in
            let data = try? JSONEncoder().encode(request)
            let fields = data.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]
            self?.sent.append(fields?["type"] as? String ?? "")
        }
        works.shown.draft = "fix it"
        works.ask()
        hear(named("1"))
        if !working {
            hear(.agent(work: "1", .over(stopped: false)))
            hear(.changed(work: "1", files: ["a.py": Change(added: 1, removed: 0)]))
        }
        sent = []
    }

    func hear(_ message: Message) { works.hear(message) }
    func named(_ id: String) -> Message {
        .work(WorkNote(id: id, name: "fix it", asked: "fix it", said: "", landed: false, working: true))
    }
}

@MainActor
@Test func aWorkThatCannotBeRenamedGoesOn() {
    let project = Project(working: true)
    project.hear(.failed(to: "rename", work: "1", reason: "no"))
    project.hear(.failed(to: "code", work: nil, reason: "no"))
    #expect(project.work.phase == .working)
}

@MainActor
@Test func stoppingIsAskedOnceAndLastsUntilItHas() {
    let project = Project(working: true)
    project.works.stop()
    project.works.stop()
    project.hear(.agent(work: "1", .thought("Still at it.")))
    #expect(project.sent == ["stop"])
    #expect(project.work.phase == .stopping)
    project.hear(.agent(work: "1", .over(stopped: true)))
    #expect(project.work.phase == .waiting(stopped: true))
}

@MainActor
@Test func aWorkIsStoppedThoughItHasNoNameYet() {
    let project = Project(working: true)
    project.works.new()
    project.works.shown.draft = "and this"
    project.works.ask()
    project.works.stop()
    #expect(!project.sent.contains("stop"))
    project.hear(project.named("2"))
    #expect(project.sent.last == "stop")
}

@MainActor
@Test func whatIsInTheProjectIsToldApartFromWhatIsNot() {
    let project = Project(working: false)
    #expect(!project.work.landed)
    project.hear(.landed(work: "1"))
    #expect(project.work.landed)
    project.work.draft = "and more"
    project.works.ask()
    #expect(!project.work.landed)
    project.hear(.refused(work: "1", ["a.py"]))
    project.hear(.agent(work: "1", .over(stopped: false)))
    #expect(!project.work.landed)
    #expect(project.work.problem != nil)
    #expect(project.work.phase.isWaiting)
}

@MainActor
@Test func aWorkIsDeletedOnceAndComesBackIfItCannotBe() {
    let project = Project(working: false)
    project.works.delete(project.work)
    project.works.delete(project.work)
    #expect(project.sent == ["delete"])
    project.hear(.failed(to: "delete", work: "1", reason: "no"))
    #expect(project.work.canDelete)
    project.works.delete(project.work)
    project.hear(.closed(work: "1"))
    #expect(project.works.all.isEmpty)
}

@Test func theCoreTellsWhatHasLanded() throws {
    let line = Data(#"{"type":"landed","work":"1","count":2}"#.utf8)
    guard case .landed("1")? = Message(line: line) else {
        Issue.record("it is not understood")
        return
    }
}

@MainActor
@Test func nothingIsLeftAtWorkWithoutTheCore() {
    let project = Project(working: true)
    project.works.new()
    project.hear(.failed(to: "core", work: nil, reason: "gone"))
    #expect(!project.works.isWorking)
}

@MainActor
@Test func aLateFailureDoesNotInterruptAnotherRequest() {
    let project = Project(working: false)
    let previous = project.work
    project.works.new()
    project.works.shown.draft = "fix something else"
    project.works.ask()
    project.works.show(previous)
    project.works.mapped = true
    project.hear(.failed(to: "ask", work: nil, reason: "no room"))
    #expect(project.works.shown === previous)
    #expect(project.works.mapped)
    #expect(project.works.next.draft == "fix something else")
    #expect(project.works.next.problem == "no room")
}

@MainActor
@Test func aRequestTheCoreRefusesCanBeSentAgain() {
    let project = Project(working: true)
    project.works.new()
    project.works.shown.draft = "and this"
    project.works.ask()
    project.hear(.failed(to: "ask", work: nil, reason: "no"))
    #expect(project.works.all.count == 1)
    #expect(project.works.shown === project.works.next)
    #expect(project.works.shown.canAsk)
}
