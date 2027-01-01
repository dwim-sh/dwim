import SwiftUI
import Theme

/// Welcome and a project with nothing asked in it yet have the same page:
/// a heading, where to write, and rows to choose from. Going from one to
/// the other leaves each where it was.
enum StartPage {
    static let width: CGFloat = 680
    /// The most there is above the heading.
    static let top: CGFloat = 120
    /// What rows and the heading have on each side to line up with the text
    /// that is written.
    static let inset: CGFloat = 16
}

struct StartHeading: View {
    let title: String
    let detail: String
    @Environment(\.theme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 26, weight: .semibold))
                .lineLimit(1)
                .truncationMode(.middle)
            Text(detail)
                .font(.system(size: 14))
                .foregroundStyle(theme.tint(.quiet))
                .lineLimit(1)
        }
        .padding(.horizontal, StartPage.inset)
        .padding(.bottom, 24)
    }
}

/// Something to begin with, across the page. The one that Return is for
/// says so.
struct StartRow: View {
    let icon: String
    var tint: Color?
    let title: String
    let detail: String
    var hint = ""
    var chosen = false
    let action: () -> Void
    @Environment(\.theme) private var theme
    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                Image(systemName: icon)
                    .font(.system(size: 15))
                    .foregroundStyle(tint ?? theme.tint(.quiet))
                    .frame(width: 22)
                Text(title).font(.system(size: 14, weight: .medium)).lineLimit(1).layoutPriority(1)
                Text(detail)
                    .foregroundStyle(theme.tint(.quiet))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 12)
                Text(chosen ? "↩" : hint)
                    .foregroundStyle(theme.tint(.quiet))
                    .accessibilityHidden(true)
            }
            .padding(.horizontal, StartPage.inset)
            .frame(height: 42)
            .background(
                theme.tint(.link).opacity(chosen ? 0.28 : hovered ? 0.14 : 0),
                in: .rect(cornerRadius: 10, style: .continuous)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

/// The surface that is written on.
struct WritingSurface: ViewModifier {
    static let padding = EdgeInsets(top: 12, leading: 16, bottom: 12, trailing: 12)
    static var minimumHeight: CGFloat {
        WritingField.minimumHeight.rounded(.up) + padding.top + padding.bottom
    }
    static let bottom: CGFloat = 20
    static let pageInsets = EdgeInsets(top: 20, leading: 28, bottom: bottom, trailing: 28)
    @Environment(\.theme) private var theme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        content
            .padding(Self.padding)
            .frame(maxWidth: StartPage.width)
            .contentShape(Rectangle())
            .background(theme.tint(.part), in: shape)
            .overlay(shape.strokeBorder(theme.tint(.link).opacity(0.5)))
    }
}
