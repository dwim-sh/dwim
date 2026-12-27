import SwiftUI

/// Text as the agent writes it: Markdown, a line at a time.
struct Prose: View {
    let text: String

    static func read(_ text: String) -> AttributedString {
        let whole = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return (try? AttributedString(markdown: whole, options: options)) ?? AttributedString(whole)
    }

    var body: some View {
        Text(Self.read(text))
            .textSelection(.enabled)
            .lineSpacing(2)
    }
}
