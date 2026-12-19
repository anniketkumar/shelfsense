import { describe, expect, it } from "vitest";

import {
  CATEGORIES,
  catalogueHref,
  formatAdded,
  lastPage,
  pageList,
  parseCatalogueQuery,
  showingText,
} from "./admin-catalogue";

describe("parseCatalogueQuery", () => {
  it("reads search, category and page from the address", () => {
    expect(
      parseCatalogueQuery({ q: "  knit ", category: "Shoes", page: "3" }),
    ).toEqual({ q: "knit", category: "Shoes", page: 3 });
  });

  it("falls back to the defaults for missing or odd values", () => {
    expect(parseCatalogueQuery({})).toEqual({ q: "", category: "", page: 1 });
    for (const page of ["0", "-2", "1.5", "abc", "", "99999999"]) {
      expect(parseCatalogueQuery({ page }).page).toBe(1);
    }
    expect(parseCatalogueQuery({ category: "Spaceships" }).category).toBe("");
  });

  it("takes the first value when a field is repeated", () => {
    expect(parseCatalogueQuery({ q: ["a", "b"], page: ["2", "5"] })).toEqual({
      q: "a",
      category: "",
      page: 2,
    });
  });

  it("cuts a search to the 100 characters the API accepts", () => {
    expect(parseCatalogueQuery({ q: "x".repeat(150) }).q).toHaveLength(100);
  });
});

describe("catalogueHref", () => {
  it("leaves the defaults out", () => {
    expect(catalogueHref({ q: "", category: "", page: 1 })).toBe(
      "/admin/catalogue",
    );
  });

  it("puts every filter in the address and round-trips", () => {
    const query = { q: "knit & wool", category: CATEGORIES[0], page: 4 };
    const href = catalogueHref(query);
    expect(href).toBe(
      "/admin/catalogue?q=knit+%26+wool&category=Garment+Upper+body&page=4",
    );
    const params = new URL(href, "http://x").searchParams;
    expect(parseCatalogueQuery(Object.fromEntries(params))).toEqual(query);
  });
});

describe("lastPage", () => {
  it("counts whole pages, at least one", () => {
    expect(lastPage(0)).toBe(1);
    expect(lastPage(10)).toBe(1);
    expect(lastPage(11)).toBe(2);
    expect(lastPage(105_542)).toBe(10_555);
  });
});

describe("pageList", () => {
  it("shows the ends and the current page's neighbours", () => {
    expect(pageList(1, 10_555)).toEqual([1, 2, "gap", 10_555]);
    expect(pageList(50, 100)).toEqual([1, "gap", 49, 50, 51, "gap", 100]);
    expect(pageList(100, 100)).toEqual([1, "gap", 99, 100]);
  });

  it("shows a single skipped page instead of a gap", () => {
    expect(pageList(3, 5)).toEqual([1, 2, 3, 4, 5]);
    expect(pageList(1, 3)).toEqual([1, 2, 3]);
  });

  it("handles one page", () => {
    expect(pageList(1, 1)).toEqual([1]);
  });
});

describe("showingText", () => {
  it("says which rows are on the page", () => {
    expect(showingText(1, 105_542)).toBe("Showing 1–10 of 105,542");
    expect(showingText(5, 43)).toBe("Showing 41–43 of 43");
    expect(showingText(0 + 1, 0)).toBe("No products");
    expect(showingText(9, 43)).toBe("Showing 0 of 43");
  });
});

describe("formatAdded", () => {
  it("shows the day in UTC", () => {
    expect(formatAdded("2020-09-12T00:00:00Z")).toBe("12 Sep 2020");
    expect(formatAdded("2020-09-01T23:30:00Z")).toBe("01 Sep 2020");
    expect(formatAdded("not a date")).toBe("–");
  });
});
