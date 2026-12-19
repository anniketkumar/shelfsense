import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { RecRow } from "./rec-row";

const cards = (n: number) =>
  Array.from({ length: n }, (_, i) => <p key={i}>Card {i + 1}</p>);

describe("RecRow", () => {
  it("shows the title, subtitle, action and every card", () => {
    render(
      <RecRow
        title="Recommended for you"
        subtitle="Based on your orders"
        action={<a href="/all">See all</a>}
      >
        {cards(3)}
      </RecRow>,
    );
    const row = screen.getByRole("region", { name: "Recommended for you" });
    expect(
      within(row).getByRole("heading", { name: "Recommended for you" }),
    ).toBeInTheDocument();
    expect(within(row).getByText("Based on your orders")).toBeInTheDocument();
    expect(
      within(row).getByRole("link", { name: "See all" }),
    ).toBeInTheDocument();
    expect(within(row).getAllByText(/^Card/)).toHaveLength(3);
  });

  it("shows placeholder cards and is marked busy while loading", () => {
    render(
      <RecRow title="Trending" loading skeletonCount={4}>
        {cards(3)}
      </RecRow>,
    );
    const row = screen.getByRole("region", { name: "Trending" });
    expect(row).toHaveAttribute("aria-busy", "true");
    expect(screen.queryByText(/^Card/)).not.toBeInTheDocument();
    expect(screen.getByTestId("rec-row-scroller").children).toHaveLength(4);
  });

  it("scrolls one screen-width when the arrow is pressed", () => {
    render(<RecRow title="Trending">{cards(12)}</RecRow>);
    const scroller = screen.getByTestId("rec-row-scroller");
    scroller.scrollBy = vi.fn();
    Object.defineProperty(scroller, "clientWidth", { value: 900 });
    fireEvent.click(screen.getByRole("button", { name: "More in Trending" }));
    expect(scroller.scrollBy).toHaveBeenCalledWith({
      left: 900,
      behavior: "smooth",
    });
  });

  it("has no arrow when everything fits", () => {
    render(<RecRow title="Trending">{cards(6)}</RecRow>);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
