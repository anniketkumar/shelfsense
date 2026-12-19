import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { type Column, DataTable } from "./data-table";

type Row = { id: string; name: string; price: number };
const columns: Column<Row>[] = [
  { header: "Product", cell: (r) => r.name },
  { header: "Price", cell: (r) => `$${r.price}`, className: "text-right" },
];

describe("DataTable", () => {
  it("draws a header and one row per item", () => {
    const rows = [
      { id: "1", name: "Tee", price: 12 },
      { id: "2", name: "Jeans", price: 33 },
    ];
    render(
      <DataTable
        caption="Products"
        columns={columns}
        rows={rows}
        rowKey={(r) => r.id}
      />,
    );
    const table = screen.getByRole("table", { name: "Products" });
    expect(
      within(table)
        .getAllByRole("columnheader")
        .map((th) => th.textContent),
    ).toEqual(["Product", "Price"]);
    const bodyRows = within(table).getAllByRole("row").slice(1);
    expect(bodyRows).toHaveLength(2);
    expect(within(bodyRows[1]).getByText("$33")).toHaveClass("text-right");
  });

  it("shows the empty message when there are no rows", () => {
    render(
      <DataTable
        caption="Products"
        columns={columns}
        rows={[]}
        rowKey={(r) => r.id}
        emptyMessage="No products match."
      />,
    );
    expect(screen.getByText("No products match.")).toBeInTheDocument();
  });
});
