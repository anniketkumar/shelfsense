import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Pagination } from "./pagination";

const query = { q: "tee", category: "", page: 2 };

describe("Pagination", () => {
  it("links every page to the same filters", () => {
    render(<Pagination query={query} last={5} />);
    expect(screen.getByRole("link", { name: "Page 3" })).toHaveAttribute(
      "href",
      "/admin/catalogue?q=tee&page=3",
    );
    expect(screen.getByRole("link", { name: "Page 1" })).toHaveAttribute(
      "href",
      "/admin/catalogue?q=tee",
    );
    expect(screen.getByRole("link", { name: "Page 2" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("link", { name: "Next page" })).toHaveAttribute(
      "href",
      "/admin/catalogue?q=tee&page=3",
    );
  });

  it("greys out previous on the first page and next on the last", () => {
    const { unmount } = render(
      <Pagination query={{ ...query, page: 1 }} last={5} />,
    );
    expect(screen.queryByRole("link", { name: "Previous page" })).toBeNull();
    unmount();
    render(<Pagination query={{ ...query, page: 5 }} last={5} />);
    expect(screen.queryByRole("link", { name: "Next page" })).toBeNull();
    expect(screen.getByRole("link", { name: "Previous page" })).toHaveAttribute(
      "href",
      "/admin/catalogue?q=tee&page=4",
    );
  });

  it("draws skipped pages as a gap", () => {
    render(<Pagination query={{ ...query, page: 1 }} last={10_555} />);
    expect(screen.getByText("…")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Page 10555" })).toHaveTextContent(
      "10,555",
    );
  });
});
