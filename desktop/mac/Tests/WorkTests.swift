import Testing

@testable import Client
@testable import Dwim

@MainActor
@Test func whatTheAgentSaidKeepsItsFormOnceItActsOnIt() {
    let design: [Block] = [.text([]), .rule]
    let work = Work()
    work.draft = "add a discount"
    work.begin()
    // The core has cut the space around it, and what the app hears has it.
    work.hear(.said("\n\nDesign:\n\n---\n"))
    work.take(design)
    work.hear(.doing(Step(kind: .write, what: "a.py", file: "a.py")))
    work.take(Taken(text: "Design:\n\n---", ok: nil), at: 0)
    #expect(work.prose[0] == design)

    // A step it said nothing of does not get what it said before.
    work.hear(.did)
    work.take(Taken(text: "Changing b.py", ok: nil), at: 1)
    #expect(work.prose[1] == nil)

    work.hear(.over(stopped: false))
    work.draft = "and more"
    work.begin()
    #expect(work.prose.isEmpty)
}

@MainActor
@Test func changingRequestsKeepsEachDraftWithItsOwnSelection() {
    var sent: [Request] = []
    let works = Works { sent.append($0) }
    let first = works.shown
    first.draft = "fix it"
    first.about = "app.py:5"
    works.ask()
    #expect(sent.last?.about == "app.py:5")
    #expect(first.about == nil)
    first.name = "one"
    first.draft = "explain"
    first.about = "app.py:12"
    works.mapped = true
    works.show(nil)
    #expect(!works.mapped)
    #expect(works.shown.about == nil)
    works.shown.draft = "update"
    works.shown.about = "README.md"
    works.start("tour")
    #expect(sent.last?.about == nil)
    #expect(works.next.draft == "update")
    #expect(works.next.about == "README.md")
    works.show(first)
    #expect(works.shown.draft == "explain")
    #expect(works.shown.about == "app.py:12")
}

@MainActor
@Test func askingForEditedOutputDoesNotSendOrClearThePrompt() {
    var sent: [Request] = []
    let works = Works { sent.append($0) }
    let work = works.shown
    work.draft = "run"
    works.ask()
    work.name = "one"
    work.hear(.over(stopped: false))
    work.take(
        Client.Result(
            command: "demo", running: false, ok: true, wanted: false,
            rows: [.init(state: .same, text: "before")], problem: nil))
    work.draft = "do this later"
    work.about = "app.py:4"
    work.edited = "after"
    works.want()
    #expect(sent.last?.type == "want")
    #expect(sent.last?.text == "after")
    #expect(work.asked.isEmpty)
    #expect(work.draft == "do this later")
    #expect(work.about == "app.py:4")
}

@MainActor
@Test func aSuggestionDoesNotReplaceWhatIsWritten() {
    let works = Works { _ in }
    works.needsSetup = { true }
    works.shown.draft = "my idea"
    #expect(!works.suggest("show me around"))
    #expect(works.shown.draft == "my idea")

    works.shown.draft = ""
    #expect(!works.suggest("show me around"))
    #expect(works.shown.draft == "show me around")
}

@MainActor
@Test func aRequestThatCannotStartLosesNothingWritten() {
    let works = Works { _ in }
    works.shown.draft = "my idea"
    works.start("fix it")
    works.all[0].name = "1"
    works.hear(.failed(to: "copy", work: "1", reason: "no room"))
    #expect(works.all.isEmpty)
    #expect(works.shown === works.next)
    #expect(works.shown.draft.contains("fix it"))
    #expect(works.shown.draft.contains("my idea"))
}
