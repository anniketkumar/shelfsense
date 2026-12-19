import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ProductPhoto } from "./product-photo";

const BASE = { name: "Ribbed knit cardigan", category: "Garment Upper body" };

describe("ProductPhoto", () => {
  it("shows the drawn placeholder when there is no image", () => {
    render(<ProductPhoto {...BASE} imageUrl={null} />);
    expect(screen.getByTestId("product-image")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("shows the photo when there is one", () => {
    render(<ProductPhoto {...BASE} imageUrl="https://img.test/a.jpg" />);
    expect(screen.getByRole("img", { name: BASE.name })).toHaveAttribute(
      "src",
      "https://img.test/a.jpg",
    );
  });

  it("switches to the placeholder when the photo fails to load", () => {
    render(<ProductPhoto {...BASE} imageUrl="https://img.test/broken.jpg" />);
    fireEvent.error(screen.getByRole("img", { name: BASE.name }));
    expect(screen.getByTestId("product-image")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });
});
