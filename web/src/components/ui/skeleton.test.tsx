import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ProductCardSkeleton, Skeleton } from "./skeleton";

describe("Skeleton", () => {
  it("is hidden from screen readers and keeps extra classes", () => {
    render(<Skeleton className="h-4 w-20" />);
    const block = screen.getByTestId("skeleton");
    expect(block).toHaveAttribute("aria-hidden", "true");
    expect(block).toHaveClass("animate-pulse", "h-4", "w-20");
  });

  it("draws a card shape: picture, name and price lines", () => {
    render(<ProductCardSkeleton />);
    expect(screen.getAllByTestId("skeleton")).toHaveLength(3);
  });
});
