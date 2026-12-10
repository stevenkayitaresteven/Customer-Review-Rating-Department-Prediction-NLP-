const { chromium } = require('playwright');
(async () => {
  const [src, out, title] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + src, { waitUntil: 'networkidle' });
  const footer = `<div style="width:100%;font-family:'Liberation Sans',Arial,sans-serif;font-size:7.5pt;color:#5c6670;padding:0 17mm;display:flex;justify-content:space-between;">
    <span style="border-top:0.5pt solid #c9d3dd;padding-top:3pt;flex:1;display:flex;justify-content:space-between;"><span>${title}</span>
    <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></span></div>`;
  await page.pdf({ path: out, format: 'A4', printBackground: true, displayHeaderFooter: true,
    headerTemplate: '<div></div>', footerTemplate: footer, preferCSSPageSize: true });
  await browser.close();
  console.log(out);
})();
