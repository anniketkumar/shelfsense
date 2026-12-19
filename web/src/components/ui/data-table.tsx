// A simple table for the admin pages. Each column says what its header is and how to
// draw one cell. On a narrow screen the table scrolls sideways inside its box instead of
// squashing the columns.

export type Column<Row> = {
  header: string;
  cell: (row: Row) => React.ReactNode;
  /** Extra classes for this column's cells, for example "text-right". */
  className?: string;
};

type DataTableProps<Row> = {
  columns: Column<Row>[];
  rows: Row[];
  rowKey: (row: Row) => string;
  /** Read out by screen readers, for example "Products". */
  caption: string;
  emptyMessage?: string;
};

export function DataTable<Row>({
  columns,
  rows,
  rowKey,
  caption,
  emptyMessage = "Nothing to show.",
}: DataTableProps<Row>) {
  return (
    // tabIndex + role="region": on a narrow screen the box scrolls sideways, and
    // keyboard users can only scroll it if they can Tab to it.
    <div
      tabIndex={0}
      role="region"
      aria-label={caption}
      className="rounded-box border-line overflow-x-auto border bg-white"
    >
      <table className="w-full min-w-[640px] border-collapse text-[13px]">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {columns.map((col, i) => (
              <th
                key={i}
                scope="col"
                className={`border-line border-b px-3.5 py-3 text-left text-[11px] font-medium tracking-wide text-faint uppercase ${col.className ?? ""}`}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 ? (
            <tr>
              <td
                colSpan={columns.length}
                className="text-muted px-3.5 py-10 text-center"
              >
                {emptyMessage}
              </td>
            </tr>
          ) : (
            rows.map((row) => (
              <tr
                key={rowKey(row)}
                className="border-b border-[#f3efe8] last:border-b-0"
              >
                {columns.map((col, i) => (
                  <td
                    key={i}
                    className={`px-3.5 py-3 whitespace-nowrap ${col.className ?? ""}`}
                  >
                    {col.cell(row)}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}
