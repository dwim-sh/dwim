import SwiftUI

struct Welcome: View {
    let setup: ModelSetup
    let start: (SalesReport) -> Void
    @State private var report = SalesReport()
    @State private var highlighted: String?
    @State private var showOrders = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var scheme

    private var ready: Bool { setup.status?.first == false }

    var body: some View {
        GeometryReader { area in
            let compact = area.size.width < 770
            let short = area.size.height < 600
            ScrollView {
                VStack(alignment: .leading, spacing: short ? 10 : 18) {
                    HStack {
                        Text("Welcome to Dwim")
                            .font(.system(size: short ? 21 : 28, weight: .semibold, design: .rounded))
                            .lineLimit(1).minimumScaleFactor(0.7)
                        Spacer()
                        Button("Open Project…", systemImage: "folder") {
                            NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
                        }
                        .controlSize(.large)
                        .help("Open a folder with your code (⌘O)")
                    }
                    VStack(spacing: 0) {
                        banner.frame(height: short ? 84 : 132)
                        if !compact {
                            HStack(alignment: .top, spacing: 0) {
                                source.frame(maxWidth: .infinity)
                                Divider()
                                preview(compact: false).frame(width: 315)
                            }
                        } else {
                            HStack {
                                Picker("Sample", selection: $showOrders) {
                                    Text("Report").tag(false)
                                    Text("Orders").tag(true)
                                }
                                .labelsHidden().pickerStyle(.segmented).fixedSize()
                                Spacer()
                                build
                            }
                            .padding(.horizontal, 18).padding(.vertical, 10)
                            Divider()
                            if showOrders { source } else { preview(compact: true) }
                        }
                        if !compact {
                            Divider()
                            actions
                        }
                    }
                    .background(.background, in: shape)
                    .clipShape(shape)
                    .overlay(shape.strokeBorder(.primary.opacity(0.09)))
                    .shadow(color: .black.opacity(0.08), radius: 16, y: 6)
                    model
                }
                .frame(maxWidth: 828)
                .padding(short ? 14 : 24)
                .frame(maxWidth: .infinity, minHeight: area.size.height)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .onChange(of: report.grouping) { highlighted = nil }
        .onChange(of: report.paidOnly) { highlighted = nil }
    }

    private var shape: RoundedRectangle { RoundedRectangle(cornerRadius: 18, style: .continuous) }

    private var banner: some View {
        ZStack(alignment: .bottomLeading) {
            Landscape(time: scheme == .dark ? .night : .morning)
            LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .leading, endPoint: .trailing)
            VStack(alignment: .leading, spacing: 7) {
                Label("RIDGELINE SUPPLY   /   SAMPLE PROJECT", systemImage: "mountain.2.fill")
                    .font(.caption.bold()).tracking(1.1)
                Text("Turn orders into a sales report")
                    .font(.system(size: 29, weight: .medium, design: .serif))
                    .lineLimit(2).minimumScaleFactor(0.8)
            }
            .foregroundStyle(.white).padding(.horizontal, 22).padding(.vertical, 14)
        }
    }

    private var source: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("orders.csv", systemImage: "tablecells").font(.headline)
                Spacer()
                Button("Reset", systemImage: "arrow.counterclockwise") {
                    report = SalesReport()
                    highlighted = nil
                }
                .buttonStyle(.borderless)
                .help("Restore the original orders, grouping and filter")
            }
            .frame(height: 24)
            Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 0) {
                GridRow {
                    Text("Product")
                    Text("City")
                    Text("Amount").gridColumnAlignment(.trailing)
                    Text("Status").gridColumnAlignment(.trailing)
                }
                .font(.callout.weight(.medium)).foregroundStyle(.secondary).frame(height: 28)
                Divider()
                ForEach($report.orders) { $order in
                    GridRow {
                        Text(order.product)
                        Text(order.city)
                        Text("$\(order.amount)").monospacedDigit()
                        Button {
                            order.paid.toggle()
                        } label: {
                            Label(order.paid ? "Paid" : "Pending",
                                  systemImage: order.paid ? "checkmark.circle.fill" : "clock")
                                .font(.callout.weight(.medium))
                                .foregroundStyle(order.paid ? Color.green : Color.orange)
                                .padding(.horizontal, 7).padding(.vertical, 4)
                                .background((order.paid ? Color.green : Color.orange).opacity(0.1), in: Capsule())
                        }
                        .buttonStyle(.plain)
                        .help("Mark this order as \(order.paid ? "pending" : "paid")")
                        .accessibilityLabel("Order \(order.id), \(order.paid ? "paid" : "pending")")
                        .accessibilityHint("Toggle payment status")
                    }
                    .frame(height: 35)
                    .background {
                        if let highlighted, report.group(order) == highlighted, !report.paidOnly || order.paid {
                            RoundedRectangle(cornerRadius: 5).fill(.tint.opacity(0.13)).padding(.horizontal, -5)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity)
            HStack {
                Text("Click a status to change an order.")
                Spacer()
                Text("$\(report.revenue)").monospacedDigit().fontWeight(.semibold)
            }
            .font(.callout).foregroundStyle(.secondary)
        }
        .padding(20)
    }

    private func preview(compact: Bool) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Live preview", systemImage: "chart.bar.xaxis").font(.headline)
                Spacer()
                Toggle("Paid only", isOn: $report.paidOnly).toggleStyle(.switch).controlSize(.small)
            }
            .frame(height: 24)
            Picker("Group by", selection: $report.grouping) {
                ForEach(SalesReport.Grouping.allCases, id: \.self) { group in
                    Text("By \(group.rawValue.lowercased())").tag(group)
                }
            }
            .labelsHidden().pickerStyle(.segmented)
            HStack(alignment: .firstTextBaseline) {
                Text("$\(report.revenue)")
                    .font(.system(size: 30, weight: .semibold, design: .rounded))
                    .monospacedDigit().contentTransition(.numericText())
                Text("from \(report.included.count) of \(report.orders.count) orders")
                    .foregroundStyle(.secondary).font(.callout)
            }
            ReportBars(report: report, highlighted: $highlighted)
                .animation(reduceMotion ? nil : .easeInOut(duration: 0.22), value: report.output)
            Text(compact ? "Edit payments in Orders. Dwim builds a script from your preview." :
                "Hover over a bar to see which orders count.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .padding(20)
    }

    private var actions: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 15) {
                explanation.fixedSize()
                Spacer()
                build
            }
            VStack(alignment: .leading, spacing: 10) { explanation; build }
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var explanation: some View {
        Text("Dwim will write a reusable script and check it against this preview.")
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    private var build: some View {
        Button {
            if ready { start(report) } else { settings() }
        } label: {
            Label(ready ? "Build Report" : "Set Up a Model…", systemImage: ready ? "arrow.right" : "cpu")
        }
        .controlSize(.large).buttonStyle(.borderedProminent)
        .disabled(setup.busy || (ready && report.included.isEmpty))
    }

    private var model: some View {
        Button(action: settings) {
            HStack(spacing: 10) {
                if setup.busy { ProgressView().controlSize(.small) }
                else { Image(systemName: "cpu") }
                Text(setup.busy ? setup.progress : ready ? setup.summary : "This Mac, your server or a cloud provider")
                    .lineLimit(1).truncationMode(.middle)
                Spacer()
                Text("Model Settings").foregroundStyle(Color.accentColor)
                Image(systemName: "chevron.right").font(.caption)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).foregroundStyle(.secondary).padding(.horizontal, 6)
        .help("Choose where your agent runs (⌘,)")
    }

    private func settings() {
        NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
    }
}

struct ReportBars: View {
    let report: SalesReport
    @Binding var highlighted: String?

    var body: some View {
        let rows = report.totals
        let largest = max(1, rows.first?.amount ?? 0)
        VStack(alignment: .leading, spacing: 15) {
            if rows.isEmpty {
                Text("No paid orders. Mark an order paid or turn off Paid only.")
                    .foregroundStyle(.secondary)
            }
            ForEach(rows) { row in
                VStack(spacing: 6) {
                    HStack {
                        Text(row.id)
                        Spacer()
                        Text("$\(row.amount)").monospacedDigit().fontWeight(.medium)
                    }
                    GeometryReader { area in
                        Capsule().fill(.quaternary)
                        Capsule().fill(Color.teal.gradient)
                            .frame(width: area.size.width * CGFloat(row.amount) / CGFloat(largest))
                    }
                    .frame(height: 9)
                }
                .accessibilityElement(children: .combine)
                .contentShape(Rectangle())
                .onHover { inside in highlighted = inside ? row.id : nil }
            }
        }
    }
}
