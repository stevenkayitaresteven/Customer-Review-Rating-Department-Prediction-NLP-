const { chromium } = require('playwright');
// Prints the report HTML to an A4 PDF. The footer and page numbers come from the CSS (@page margin boxes),
// so the title page can stay unnumbered while counting as page 1.
(async () => {
  const [src, out] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + src, { waitUntil: 'networkidle' });
  await page.pdf({ path: out, printBackground: true, preferCSSPageSize: true });
  await browser.close();
  console.log(out);
})();
