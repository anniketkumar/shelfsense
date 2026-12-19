import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { formatPrice } from "./format";
import { ProductCard } from "./product-card";
import { garmentFor, tintFor } from "./product-image";

const tee = {
  id: "0706016001",
  name: "Relaxed cotton tee",
  category: "Garment Upper body",
  price: 12.99,
  image_url: null,
};

describe("ProductCard", () => {
  it("shows name, category and price, and links to the product page", () => {
    render(<ProductCard product={tee} />);
    expect(screen.getByText("Relaxed cotton tee")).toBeInTheDocument();
    expect(screen.getByText("Garment Upper body")).toBeInTheDocument();
    expect(screen.getByText("$12.99")).toBeInTheDocument();
    expect(screen.getByRole("link")).toHaveAttribute(
      "href",
      "/product/0706016001",
    );
  });

  it("shows the subtitle instead of the category when given", () => {
    render(<ProductCard product={tee} subtitle="Off-white" />);
    expect(screen.getByText("Off-white")).toBeInTheDocument();
    expect(screen.queryByText("Garment Upper body")).not.toBeInTheDocument();
  });

  it("shows the Exploring tag only for exploration picks", () => {
    const { rerender } = render(<ProductCard product={tee} />);
    expect(screen.queryByText("Exploring")).not.toBeInTheDocument();
    rerender(<ProductCard product={tee} exploring />);
    expect(screen.getByText("Exploring")).toBeInTheDocument();
  });

  it("calls onSelect with the product when clicked", () => {
    const onSelect = vi.fn();
    render(<ProductCard product={tee} onSelect={onSelect} />);
    fireEvent.click(screen.getByRole("link"));
    expect(onSelect).toHaveBeenCalledWith(tee);
  });

  it("tints the placeholder picture by colour", () => {
    render(<ProductCard product={tee} colour="Light blue" />);
    expect(screen.getByTestId("product-image")).toHaveStyle({
      background: "#dbe6ef",
    });
  });
});

describe("placeholder picture helpers", () => {
  it("picks a drawing from the H&M product group", () => {
    expect(garmentFor("Garment Lower body")).toBe("bottom");
    expect(garmentFor("Garment Full body")).toBe("dress");
    expect(garmentFor("Shoes")).toBe("shoe");
    expect(garmentFor("Accessories")).toBe("bag");
    expect(garmentFor("Something new")).toBe("top");
  });

  it("falls back to sand for unknown or missing colours", () => {
    expect(tintFor("Dark-green")).toEqual(tintFor("dark green"));
    expect(tintFor("Hot pink")).toEqual(tintFor(null));
  });

  it("formats prices in dollars", () => {
    expect(formatPrice(5)).toBe("$5.00");
  });
});
