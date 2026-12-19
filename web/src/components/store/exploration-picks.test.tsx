import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ProductCard } from "@/components/ui";

import { ExplorationPicks, ExplorationToggle } from "./exploration-picks";

const PRODUCT = {
  id: "0706016001",
  name: "Linen-blend shirt",
  category: "Garment Upper body",
  price: 24.99,
  image_url: null,
};

describe("ExplorationToggle", () => {
  it("marks the row so its Exploring tags are hidden, and back", () => {
    const { container } = render(
      <ExplorationPicks>
        <ExplorationToggle />
        <ProductCard product={PRODUCT} exploring />
      </ExplorationPicks>,
    );
    const toggle = screen.getByRole("switch", {
      name: "Show exploration picks",
    });
    const row = container.firstElementChild as HTMLElement;
    expect(screen.getByText("Exploring")).toHaveAttribute("data-exploring-tag");

    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(row).not.toHaveAttribute("data-hide-exploring");

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(row).toHaveAttribute("data-hide-exploring");

    fireEvent.click(toggle);
    expect(row).not.toHaveAttribute("data-hide-exploring");
  });

  it("must sit inside ExplorationPicks", () => {
    expect(() => render(<ExplorationToggle />)).toThrow(
      /inside ExplorationPicks/,
    );
  });
});
