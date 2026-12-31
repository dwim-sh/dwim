import Foundation

/// The sample, its live preview and the task given to the agent all use
/// the same orders. Amounts in this example are whole dollars.
struct SalesReport {
    enum Grouping: String, CaseIterable {
        case product = "Product", city = "City"
    }

    struct Order: Identifiable {
        let id: Int
        let product: String
        let city: String
        let amount: Int
        var paid: Bool
    }

    struct Total: Identifiable {
        let id: String
        let amount: Int
    }

    var orders = [
        Order(id: 101, product: "Daypack", city: "Portland", amount: 96, paid: true),
        Order(id: 102, product: "Lantern", city: "Seattle", amount: 48, paid: true),
        Order(id: 103, product: "Flask", city: "Bend", amount: 32, paid: false),
        Order(id: 104, product: "Lantern", city: "Bend", amount: 72, paid: true),
        Order(id: 105, product: "Daypack", city: "Seattle", amount: 144, paid: false),
        Order(id: 106, product: "Flask", city: "Portland", amount: 64, paid: true),
    ]
    var grouping = Grouping.product
    var paidOnly = true

    func group(_ order: Order) -> String { grouping == .product ? order.product : order.city }

    var included: [Order] { orders.filter { !paidOnly || $0.paid } }

    var totals: [Total] {
        Dictionary(grouping: included, by: group).map { name, rows in
            Total(id: name, amount: rows.reduce(0) { $0 + $1.amount })
        }.sorted { $0.amount == $1.amount ? $0.id < $1.id : $0.amount > $1.amount }
    }

    var revenue: Int { included.reduce(0) { $0 + $1.amount } }

    var csv: String {
        "id,product,city,amount,status\n" + orders.map {
            "\($0.id),\($0.product),\($0.city),\($0.amount),\($0.paid ? "paid" : "pending")\n"
        }.joined()
    }

    var output: String {
        (totals.map { "\($0.id): $\($0.amount)" } + ["Total: $\(revenue)"]).joined(separator: "\n")
    }

    var title: String { "\(paidOnly ? "Paid" : "All") orders by \(grouping.rawValue.lowercased())" }

    var request: String {
        """
        \(title)
        Create report.sh, a reusable POSIX shell script reading orders.csv in the current directory.
        Use standard macOS tools. The file has a header, plain comma-separated fields and whole dollar amounts.
        \(paidOnly ? "Only include rows with status paid." : "Include all rows, even pending ones.")
        Sum amount by \(grouping.rawValue.lowercased()). Sort by decreasing sum, breaking ties alphabetically.
        Print each group as Name: $amount and a final Total: $amount line. Compute from the file, never hardcode values.
        Do not change orders.csv. Show the result using exactly `sh report.sh`.
        """
    }
}
