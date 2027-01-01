import fs from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { aboutPage, cvPage, contactPage } from './pages.mjs';
import { neurevReviewPage } from './neurev-review.mjs';
import { avatarPage } from './avatar.mjs';
import { capturePage } from './capture.mjs';

const root = process.cwd();
const site = JSON.parse(await fs.readFile(path.join(root, 'data/site.json'), 'utf8'));
const imageManifest = JSON.parse(await fs.readFile(path.join(root, 'data/image-manifest.json'), 'utf8'));
// Per-URL sitemap <lastmod>. One global date meant a CSS-only commit told
// crawlers all 36 pages had changed, which is a false signal on every page that
// did not. Each URL now keeps the date already recorded in the committed
// sitemap for as long as that page's bytes are unchanged; only a page that
// actually differs is re-stamped.
//
// Reproducible by construction: CI's diff gate requires built output to equal
// committed output, so in a fresh CI build every page compares equal, every
// date carries forward, and sitemap.xml rebuilds byte-identically. The
// SITE_LASTMOD pin still applies to genuinely-changed pages.
const nowIso = process.env.SITE_LASTMOD || (() => {
  try {
    return execSync('git log -1 --format=%cs', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
  } catch {
    return new Date().toISOString().slice(0, 10);
  }
})();

const previousLastmod = (() => {
  try {
    const xml = readFileSync(path.join(root, 'sitemap.xml'), 'utf8');
    return new Map([...xml.matchAll(/<loc>([^<]+)<\/loc>\s*<lastmod>([^<]+)<\/lastmod>/g)].map(([, loc, mod]) => [loc, mod]));
  } catch {
    return new Map();
  }
})();
const pageChanged = new Map();

function imageSize(src) {
  const size = imageManifest[src];
  if (!size) console.warn(`[build] no manifest entry for image: ${src}`);
  return size;
}

// Deterministic "streamlines and events" motif: thin flow lines (physics) crossed
// by a few event dots (neural). Seeded so every build produces identical bytes,
// which the CI reproducibility gate requires.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(text) {
  let h = 2166136261;
  for (const ch of String(text)) {
    h ^= ch.charCodeAt(0);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function motifSvg({ width = 960, height = 480, lines = 9, dots = 11, seed = 7, className = 'motif' } = {}) {
  const rand = mulberry32(seed);
  const paths = [];
  for (let i = 0; i < lines; i += 1) {
    const baseY = height * ((i + 0.6) / (lines + 0.2));
    const amp = height * (0.05 + rand() * 0.08);
    const freq = 1.2 + rand() * 1.6;
    const phase = rand() * Math.PI * 2;
    const drift = (rand() - 0.5) * height * 0.18;
    const points = [];
    const steps = 24;
    for (let s = 0; s <= steps; s += 1) {
      const t = s / steps;
      const x = t * width;
      const y = baseY + drift * t + amp * Math.sin(t * Math.PI * freq + phase) * (0.35 + 0.65 * Math.sin(t * Math.PI));
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    paths.push(`<polyline points="${points.join(' ')}" />`);
  }
  const circles = [];
  for (let i = 0; i < dots; i += 1) {
    const x = width * (0.06 + rand() * 0.88);
    const y = height * (0.1 + rand() * 0.8);
    const r = 1.8 + rand() * 1.6;
    circles.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" />`);
  }
  return `<svg class="${className}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false"><g class="motif-lines">${paths.join('')}</g><g class="motif-dots">${circles.join('')}</g></svg>`;
}

// Media well: inline SVG diagrams (so they pick up theme tokens) or a raster.
function mediaHtml(src, { alt = '', prefix = '', cover = false, className = 'media' } = {}) {
  if (!src) return '';
  if (src.endsWith('.svg')) {
    const svg = inlineSvg(src);
    if (svg) return `<div class="${className}" role="img" aria-label="${escapeHtml(alt)}">${svg}</div>`;
  }
  return `<div class="${className}">${imgTag(src, { alt, prefix, className: cover ? 'fit-cover' : '' })}</div>`;
}

// Logos and app icons are "marks": shown as a small badge, never as hero media.
function isMark(src = '') {
  return !src.endsWith('.svg') && /icon|logo|mark|nobg|PlatoCave|Nano\.webp|Ora\.webp/i.test(src);
}

function sectionHead({ eyebrow = '', title, subtitle = '', track = '' }) {
  return `<div class="section-head reveal"${track ? ` data-track="${track}"` : ''}>
      ${eyebrow ? `<span class="eyebrow">${escapeHtml(eyebrow)}</span>` : ''}
      <h2 class="section-title">${escapeHtml(title)}</h2>
      ${subtitle ? `<p class="section-subtitle">${escapeHtml(subtitle)}</p>` : ''}
    </div>`;
}

function imgTag(src, { alt = '', className = '', prefix = '', eager = false } = {}) {
  const size = imageSize(src);
  const dims = size ? ` width="${size.width}" height="${size.height}"` : '';
  const loading = eager ? '' : ' loading="lazy"';
  return `<img${className ? ` class="${className}"` : ''} src="${prefix}${src}" alt="${escapeHtml(alt)}"${dims}${loading} decoding="async" />`;
}

const tagLabels = {
  'paper-note': 'Paper note',
  'research-journal': 'Research journal',
  'state-of-research': 'State of research'
};

const trackMeta = {
  physics: {
    slug: 'research-physics.html',
    label: 'SmartDATA Lab',
    name: 'Physics & simulation projects',
    kicker: 'SmartDATA Lab · Smart Diagnostics, Acoustics, and Time-Series Analysis',
    description: 'Machine-learning surrogates for particle-resolved simulations of settling suspensions with the SmartDATA Lab at UF: equivariant one-particle networks, superposition, and pre-registered evaluation.'
  },
  cnel: {
    slug: 'research-cnel.html',
    label: 'CNEL',
    name: 'CNEL projects',
    kicker: 'Computational NeuroEngineering Lab',
    description: 'Voltage imaging, biological time-series modeling, and experiment infrastructure connected to CNEL research at UF.',
    links: [
      { href: 'research-archive.html#cnel', label: 'Research archive: dated timeline' },
      { href: 'neurev/review/index.html', label: 'NeuRev Review: label calcium events' }
    ]
  },
  sps: {
    slug: 'research-sps.html',
    label: 'IEEE SPS @ UF',
    name: 'IEEE SPS & independent projects',
    kicker: 'IEEE Signal Processing Society at UF · independent work',
    description: 'Workshops, student research projects, and open-source systems through IEEE SPS at UF, alongside the apps and tools I build independently: Ora, Gradus, and Media Cull Suite.'
  }
};

function escapeHtml(value = '') {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function iconSvg(icon) {
  const attrs = 'aria-hidden="true" focusable="false" viewBox="0 0 24 24"';
  const icons = {
    github: `<svg ${attrs}><path d="M12 2C6.48 2 2 6.59 2 12.25c0 4.53 2.87 8.36 6.84 9.72.5.09.68-.22.68-.49l-.01-1.89c-2.78.62-3.37-1.22-3.37-1.22-.45-1.18-1.11-1.5-1.11-1.5-.91-.64.07-.63.07-.63 1 .07 1.53 1.06 1.53 1.06.9 1.56 2.35 1.11 2.92.85.09-.67.35-1.11.63-1.37-2.22-.26-4.55-1.14-4.55-5.05 0-1.12.39-2.03 1.03-2.74-.1-.26-.45-1.3.1-2.71 0 0 .84-.28 2.75 1.05A9.3 9.3 0 0 1 12 7.01c.85 0 1.7.12 2.5.34 1.9-1.33 2.74-1.05 2.74-1.05.55 1.41.2 2.45.1 2.71.64.71 1.03 1.62 1.03 2.74 0 3.92-2.34 4.79-4.57 5.04.36.32.68.94.68 1.9l-.01 2.79c0 .27.18.59.69.49A10.08 10.08 0 0 0 22 12.25C22 6.59 17.52 2 12 2Z"/></svg>`,
    linkedin: `<svg ${attrs}><path d="M6.94 8.95H3.57V20h3.37V8.95ZM5.25 4C4.17 4 3.3 4.86 3.3 5.92c0 1.08.87 1.94 1.95 1.94s1.95-.86 1.95-1.94C7.2 4.86 6.33 4 5.25 4Zm15.45 9.76c0-3.17-1.69-4.64-3.94-4.64-1.82 0-2.63 1-3.08 1.71V8.95h-3.37V20h3.37v-6.14c0-1.65.31-3.24 2.35-3.24 2 0 2.03 1.88 2.03 3.34V20h3.37v-6.24Z"/></svg>`,
    x: `<svg ${attrs}><path d="M14.4 10.55 21.48 2h-1.68l-6.15 7.43L8.75 2H3.1l7.42 11.23L3.1 22h1.68l6.49-7.65L16.45 22h5.65l-7.7-11.45Zm-2.3 2.78-.75-1.12-5.98-8.9h2.57l4.83 7.19.75 1.12 6.28 9.35h-2.57l-5.13-7.64Z"/></svg>`,
    orcid: `<svg ${attrs}><path d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20ZM8.43 16.66H6.92V9.38h1.51v7.28ZM7.67 8.39a.88.88 0 1 1 0-1.76.88.88 0 0 1 0 1.76Zm5.24 8.27h-2.74V7.11h2.74c3.53 0 5.08 2.52 5.08 4.78 0 2.46-1.92 4.77-5.08 4.77Zm-.23-8.18h-.99v6.81h.99c3.11 0 3.75-2.36 3.75-3.4 0-1.69-1.08-3.41-3.75-3.41Z"/></svg>`,
    scholar: `<svg ${attrs}><path d="M12 3 2 9l10 6 8.18-4.91V16h1.5V9L12 3Zm0 13.74L5.5 12.9v3.07c0 1.55 2.91 3.03 6.5 3.03s6.5-1.48 6.5-3.03V12.9L12 16.74Z"/></svg>`
  };

  return icons[icon] || `<svg ${attrs}><path d="M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17Zm-1 4h2v5h-2v-5Zm0 7h2v2h-2v-2Z"/></svg>`;
}

function profileIconLink(profile, className = 'icon-link') {
  const label = escapeHtml(profile.label);
  return `<a class="${className}" href="${profile.href}" target="_blank" rel="${profile.rel}" aria-label="${label}" title="${label}">${iconSvg(profile.icon)}<span class="sr-only">${label}</span></a>`;
}

function formatDate(value) {
  return new Date(`${value}T00:00:00`).toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric'
  });
}

// Search Console / Bing Webmaster HTML-tag verification. DNS TXT is the better
// route -- it verifies a domain property covering every subdomain and needs no
// repo change at all -- but this covers the URL-prefix property case: paste a
// token into data/site.json and rebuild. Emitted only on the property root,
// since a verification tag is never read anywhere else.
function verificationMeta(outputPath) {
  if (outputPath !== 'index.html') return '';
  const v = site.verification || {};
  return [
    v.google ? `<meta name="google-site-verification" content="${escapeHtml(v.google)}" />` : '',
    v.bing ? `<meta name="msvalidate.01" content="${escapeHtml(v.bing)}" />` : ''
  ].filter(Boolean).map((tag) => `\n  ${tag}`).join('');
}

function canonicalFor(outputPath) {
  if (outputPath === 'index.html') return `${site.siteUrl}/`;
  return `${site.siteUrl}/${outputPath}`;
}

function prefixFor(outputPath) {
  const depth = outputPath.split('/').length - 1;
  return depth > 0 ? '../'.repeat(depth) : '';
}

function nav(outputPath) {
  const prefix = prefixFor(outputPath);
  return `<header class="site-header">
  <a class="skip-link" href="#main">Skip to content</a>
  <div class="container navbar" role="navigation" aria-label="Primary">
    <a class="brand" href="${prefix}index.html" aria-label="${site.name} — home">
      <span class="brand-copy">
        <span class="brand-name">${site.name}</span>
      </span>
    </a>

    <button class="burger" id="burger" aria-label="Open menu" aria-expanded="false" aria-controls="navlinks">
      <span aria-hidden="true">☰</span>
    </button>

    <nav class="navlinks" id="navlinks">
      <a class="navlink" href="${prefix}index.html" data-route="index.html">Home</a>
      <a class="navlink" href="${prefix}about.html" data-route="about.html">About</a>
      <a class="navlink" href="${prefix}cv.html" data-route="cv.html">CV</a>
      <a class="navlink" href="${prefix}research.html" data-route="research.html">Research</a>
      <a class="navlink" href="${prefix}blog.html" data-route="blog.html">Writing</a>
      <a class="navlink" href="${prefix}contact.html" data-route="contact.html">Contact</a>
    </nav>

    <div class="nav-right">
      ${site.profiles.filter((profile) => profile.header).map((profile) => profileIconLink(profile)).join('')}
    </div>

    <button class="icon-link theme-toggle" type="button" data-theme-toggle aria-label="Switch to dark theme" title="Switch theme">
      <svg class="icon-sun" aria-hidden="true" focusable="false" viewBox="0 0 24 24"><path d="M12 7.5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9Zm0-5.5 1.8 3.2H10.2L12 2Zm0 20-1.8-3.2h3.6L12 22ZM2 12l3.2-1.8v3.6L2 12Zm20 0-3.2 1.8v-3.6L22 12ZM4.6 4.6l3.5 1-2.5 2.5-1-3.5Zm14.8 14.8-3.5-1 2.5-2.5 1 3.5Zm0-14.8-1 3.5-2.5-2.5 3.5-1ZM4.6 19.4l1-3.5 2.5 2.5-3.5 1Z"/></svg>
      <svg class="icon-moon" aria-hidden="true" focusable="false" viewBox="0 0 24 24"><path d="M20.6 14.6A8.6 8.6 0 0 1 9.4 3.4 8.9 8.9 0 0 0 3 12a9 9 0 0 0 9 9 8.9 8.9 0 0 0 8.6-6.4Z"/></svg>
      <span class="sr-only">Switch theme</span>
    </button>
  </div>
</header>`;
}

function footer(outputPath) {
  const prefix = prefixFor(outputPath);
  return `<footer class="footer">
  <div class="container footer-row">
    <div class="footer-copy">
      <div class="footer-label">${site.name}</div>
      <p>Machine learning for physical and neural systems at the University of Florida.</p>
      <div class="footer-meta">© <span id="year"></span> ${site.name} · Built for GitHub Pages</div>
    </div>

    <div class="footer-group">
      <div class="footer-label">Browse</div>
      <div class="footer-links">
        <a href="${prefix}index.html">Home</a>
        <a href="${prefix}about.html">About</a>
        <a href="${prefix}cv.html">CV</a>
        <a href="${prefix}research.html">Research</a>
        <a href="${prefix}blog.html">Writing</a>
        <a href="${prefix}awards.html">Awards</a>
        <a href="${prefix}photography.html">Photography</a>
        <a href="${prefix}neurev/review/index.html">NeuRev Review</a>
        <a href="${prefix}contact.html">Contact</a>
      </div>
    </div>

    <div class="footer-group">
      <div class="footer-label">Profiles</div>
      <div class="footer-links profile-links">
        ${site.profiles.map((profile) => profileIconLink(profile, 'profile-icon')).join('')}
      </div>
    </div>
  </div>
</footer>`;
}

function personSchema() {
  return {
    '@type': 'Person',
    '@id': `${site.siteUrl}/#person`,
    name: site.name,
    url: `${site.siteUrl}/`,
    image: `${site.siteUrl}/assets/img/me/Raul_me.webp`,
    jobTitle: site.jobTitle,
    description: site.longBio,
    email: `mailto:${site.email}`,
    knowsAbout: [
      'Scientific machine learning',
      'Computational fluid dynamics (CFD) surrogate modeling',
      'Equivariant deep learning',
      'Particle-laden flows',
      'Signal processing',
      'Time-series machine learning',
      'Neuroengineering',
      'Electroencephalography (EEG)',
      'State-space models',
      'Statistical detection',
      'Research software engineering',
      'Python',
      'PyTorch',
      'GPU computing'
    ],
    alumniOf: {
      '@type': 'CollegeOrUniversity',
      name: 'University of Florida',
      url: 'https://www.ufl.edu/'
    },
    homeLocation: {
      '@type': 'Place',
      name: site.location
    },
    affiliation: site.affiliations.map((entry) => ({
      '@type': entry.type,
      name: entry.name,
      ...(entry.url ? { url: entry.url } : {})
    })),
    sameAs: site.sameAs
  };
}

function publicationSchema() {
  return (site.publications || []).map((pub) => ({
    '@type': 'ScholarlyArticle',
    '@id': `${site.siteUrl}/research.html#${pub.id}`,
    headline: pub.title,
    name: pub.title,
    author: pub.authors.map((name) => (name === site.name
      ? { '@id': `${site.siteUrl}/#person` }
      : { '@type': 'Person', name })),
    datePublished: pub.datePublished,
    url: pub.url,
    identifier: pub.identifier,
    ...(pub.doi ? { sameAs: pub.doi } : {}),
    publisher: { '@type': 'Organization', name: pub.publisher },
    mainEntityOfPage: `${site.siteUrl}/research.html`
  }));
}

function websiteSchema() {
  return {
    '@type': 'WebSite',
    '@id': `${site.siteUrl}/#website`,
    url: `${site.siteUrl}/`,
    name: site.name,
    description: site.longBio,
    publisher: { '@id': `${site.siteUrl}/#person` },
    inLanguage: 'en-US'
  };
}

function pageShell({
  outputPath,
  title,
  description,
  type = 'website',
  pageType = 'WebPage',
  image = `${site.siteUrl}/assets/img/og-card.png`,
  imageAlt = `${site.name} — machine learning for physical and neural systems at the University of Florida`,
  main,
  schemaExtras = []
}) {
  // Social scrapers don't render SVG og:images; substitute the raster card.
  if (image.endsWith('.svg')) {
    image = `${site.siteUrl}/assets/img/og-card.png`;
    imageAlt = `${site.name} — machine learning for physical and neural systems at the University of Florida`;
  }
  const prefix = prefixFor(outputPath);
  const canonical = canonicalFor(outputPath);
  const graph = [
    personSchema(),
    websiteSchema(),
    {
      '@type': pageType,
      '@id': `${canonical}#webpage`,
      url: canonical,
      name: title,
      description,
      inLanguage: 'en-US',
      about: { '@id': `${site.siteUrl}/#person` },
      // ProfilePage requires mainEntity -- it is how a crawler knows whose
      // profile this is. Harmless on the other page types, but only emitted
      // where it is actually specified.
      ...(pageType === 'ProfilePage' ? { mainEntity: { '@id': `${site.siteUrl}/#person` } } : {}),
      isPartOf: { '@id': `${site.siteUrl}/#website` }
    },
    ...schemaExtras
  ];

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${escapeHtml(title)}</title>
  <meta name="description" content="${escapeHtml(description)}" />
  <meta name="author" content="${site.name}" />
  <meta name="robots" content="index, follow, max-image-preview:large" />${verificationMeta(outputPath)}
  <meta name="theme-color" content="#f3f0e9" media="(prefers-color-scheme: light)" />
  <meta name="theme-color" content="#171412" media="(prefers-color-scheme: dark)" />
  <meta property="og:locale" content="en_US" />
  <meta property="og:type" content="${type}" />
  <meta property="og:title" content="${escapeHtml(title)}" />
  <meta property="og:description" content="${escapeHtml(description)}" />
  <meta property="og:url" content="${canonical}" />
  <meta property="og:site_name" content="${site.name}" />
  <meta property="og:image" content="${image}" />
  <meta property="og:image:alt" content="${escapeHtml(imageAlt)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="${escapeHtml(title)}" />
  <meta name="twitter:description" content="${escapeHtml(description)}" />
  <meta name="twitter:image" content="${image}" />
  <meta name="twitter:image:alt" content="${escapeHtml(imageAlt)}" />
  <link rel="canonical" href="${canonical}" />
  <link rel="alternate" type="application/rss+xml" title="${escapeHtml(site.name)} Writing RSS" href="${prefix}rss.xml" />
  <link rel="icon" href="${prefix}assets/img/favicon.svg" type="image/svg+xml" />
  <link rel="icon" href="${prefix}assets/img/favicon-48.png" type="image/png" sizes="48x48" />
  <link rel="apple-touch-icon" href="${prefix}assets/img/apple-touch-icon.png" />
  <script>(function(){var d=document.documentElement;d.classList.add('js');var t=null;try{t=localStorage.getItem('theme');}catch(e){}if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)t='dark';if(t==='dark')d.setAttribute('data-theme','dark');})();</script>
  <link rel="preload" href="${prefix}assets/fonts/fraunces-latin-var.woff2" as="font" type="font/woff2" crossorigin />
  <link rel="preload" href="${prefix}assets/fonts/source-serif-4-latin-var.woff2" as="font" type="font/woff2" crossorigin />
  <link rel="stylesheet" href="${prefix}assets/css/styles.css" />
  <script type="application/ld+json">${JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }).replace(/</g, '\\u003c')}</script>
</head>
<body>
  ${nav(outputPath)}
  <main id="main">${main}</main>
  ${footer(outputPath)}
  <script src="${prefix}assets/js/site.js"></script>
</body>
</html>`;
}

async function loadJson(file) {
  return JSON.parse(await fs.readFile(path.join(root, file), 'utf8'));
}

function uniqueTags(items) {
  return [...new Set(items.flatMap((item) => item.tags || []))].sort((a, b) => a.localeCompare(b));
}

function searchText(parts) {
  return parts.filter(Boolean).join(' ').toLowerCase();
}

function renderMarkdown(markdown) {
  const lines = markdown.trim().split('\n');
  const blocks = [];
  let paragraph = [];
  let list = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    blocks.push(`<p>${paragraph.join(' ')}</p>`);
    paragraph = [];
  };

  const flushList = () => {
    if (!list.length) return;
    blocks.push(`<ul>${list.map((item) => `<li>${item}</li>`).join('')}</ul>`);
    list = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushList();
      continue;
    }
    if (line.startsWith('- ')) {
      flushParagraph();
      list.push(inlineMarkdown(line.slice(2)));
      continue;
    }
    const imageMatch = line.match(/^!\[([^\]]*)\]\((\S+)(?:\s+"([^"]+)")?\)$/);
    if (imageMatch) {
      flushParagraph();
      flushList();
      const [, alt, src, caption] = imageMatch;
      blocks.push(`<figure class="writeup-figure"><img class="figure-img" src="${escapeHtml(src)}" alt="${escapeHtml(alt)}" loading="lazy" decoding="async" />${caption ? `<figcaption>${inlineMarkdown(caption)}</figcaption>` : ''}</figure>`);
      continue;
    }
    flushList();
    if (line.startsWith('## ')) {
      flushParagraph();
      blocks.push(`<h2>${inlineMarkdown(line.slice(3))}</h2>`);
      continue;
    }
    if (line.startsWith('### ')) {
      flushParagraph();
      blocks.push(`<h3>${inlineMarkdown(line.slice(4))}</h3>`);
      continue;
    }
    paragraph.push(inlineMarkdown(line));
  }

  flushParagraph();
  flushList();
  return blocks.join('\n');
}

function inlineMarkdown(value) {
  return escapeHtml(value)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*([^*\n]+?)\*(?!\w)/g, '$1<em>$2</em>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
}

function parseFrontmatter(text) {
  const match = text.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
  if (!match) throw new Error('Missing frontmatter');
  const metaLines = match[1].split('\n');
  const meta = {};
  let currentKey = null;
  for (const line of metaLines) {
    if (line.startsWith('  - ')) {
      meta[currentKey] ||= [];
      meta[currentKey].push(line.slice(4).trim());
      continue;
    }
    const keyMatch = line.match(/^([A-Za-z0-9_]+):\s*(.*)$/);
    if (!keyMatch) continue;
    currentKey = keyMatch[1];
    const value = keyMatch[2].trim();
    if (!value) {
      meta[currentKey] = [];
      continue;
    }
    meta[currentKey] = value;
  }
  return { meta, body: match[2].trim() };
}

async function loadWriting() {
  const dir = path.join(root, 'content/writing');
  const entries = await fs.readdir(dir);
  const posts = [];
  for (const entry of entries) {
    if (!entry.endsWith('.md')) continue;
    const text = await fs.readFile(path.join(dir, entry), 'utf8');
    const { meta, body } = parseFrontmatter(text);
    // `draft: true` keeps a staged post out of the build entirely (no page,
    // no index card, no RSS/sitemap entry) until the flag is removed.
    if (String(meta.draft).toLowerCase() === 'true') continue;
    posts.push({
      ...meta,
      topics: Array.isArray(meta.topics) ? meta.topics : [],
      relatedProjects: Array.isArray(meta.relatedProjects) ? meta.relatedProjects : [],
      takeaways: Array.isArray(meta.takeaways) ? meta.takeaways : [],
      body,
      bodyHtml: renderMarkdown(body),
      url: `notes/${meta.slug}.html`
    });
  }
  return posts.sort((a, b) => b.date.localeCompare(a.date));
}

// The meta line reads "Track · topic · topic"; the first segment is coloured
// with the track accent so the research taxonomy is visible on every card.
function metaHtml(meta) {
  const parts = String(meta || '').split(' · ').map((part) => part.trim()).filter(Boolean);
  if (!parts.length) return '';
  const [first, ...rest] = parts;
  return `<div class="meta"><span class="track">${escapeHtml(first)}</span>${rest.map((part) => ` · ${escapeHtml(part)}`).join('')}</div>`;
}

function cardProject(project, prefix = '', extraClass = '') {
  const href = `${prefix}projects/${project.slug}.html`;
  const cover = !project.img.endsWith('.svg') && /cover|photo/.test(project.imgFit || '');
  const mediaClass = isMark(project.img) ? 'media media-mark' : 'media';
  return `<article class="card record-card reveal filter-card ${extraClass}" data-track="${escapeHtml(project.track || '')}" data-filter-item data-tags="${escapeHtml((project.tags || []).join(','))}" data-search="${escapeHtml(searchText([project.title, project.subtitle, project.desc, ...(project.tags || []), ...(project.pills || [])]))}">
  ${mediaHtml(project.img, { alt: project.imgAlt || project.title, prefix, cover, className: mediaClass })}
  ${metaHtml(project.meta)}
  <h3><a href="${href}">${escapeHtml(project.title)}</a></h3>
  <p>${escapeHtml(project.desc || project.subtitle || '')}</p>
  <div class="pill-row">${(project.pills || []).map((pill) => `<span class="pill">${escapeHtml(pill)}</span>`).join('')}</div>
  <span class="read" aria-hidden="true">Read the project →</span>
</article>`;
}

// Organisation marks. Neutral by construction: an entry renders its name,
// optionally its mark, optionally a link, and nothing else -- no relationship
// word is emitted unless `label` is supplied, so the markup asserts no funding,
// sponsorship or endorsement. `logo` is optional too: with no logo the name is
// set in type, which is the escape hatch for any mark we would rather not
// reproduce.
const ORG_GROUND = { blend: 'org-mark--blend', own: 'org-mark--own-ground' };

function orgList(orgs, { prefix = '', className = 'org-list', names = true } = {}) {
  const entries = names ? orgs : orgs.filter((org) => org.logo);
  if (!entries.length) return '';
  return `<ul class="${className}"${names ? '' : ' aria-hidden="true"'}>${entries.map((org) => {
    const variant = ORG_GROUND[org.ground] || '';
    const mark = org.logo
      ? `<span class="org-mark${variant ? ` ${variant}` : ''}">${imgTag(org.logo, { alt: '', prefix })}</span>`
      : '';
    // Marks-only strips are decorative repetition of names the surrounding copy
    // already carries, so alt="" (WCAG H67) and the list is hidden wholesale.
    if (!names) return `<li class="org-item">${mark}</li>`;
    const body = `${mark}<span class="org-body"><span class="org-name">${escapeHtml(org.name)}</span>${org.label ? `<span class="org-label meta">${escapeHtml(org.label)}</span>` : ''}</span>`;
    // An anchor is only ever produced alongside visible name text, so an <a>
    // wrapping a bare alt="" image -- axe `link-name`, serious -- cannot occur.
    const link = org.url
      ? `<a class="org-link" href="${org.url}" target="_blank" rel="noreferrer">${body}</a>`
      : `<span class="org-link">${body}</span>`;
    return `<li class="org-item${mark ? '' : ' org-item--type'}">${link}</li>`;
  }).join('')}</ul>`;
}

function markCard(project, prefix = '') {
  const badge = project.icon
    ? imgTag(project.icon, { alt: '', prefix })
    : `<span aria-hidden="true">${escapeHtml(project.name.charAt(0))}</span>`;
  return `<article class="card mark-card reveal" data-track="${escapeHtml(project.track || 'sps')}">
  <div class="mark-row">
    <div class="mark">${badge}</div>
    <div>
      <div class="meta"><span class="track">${escapeHtml(project.label)}</span></div>
      <h3>${escapeHtml(project.name)}</h3>
    </div>
  </div>
  <p>${escapeHtml(project.description)}</p>
  <div class="cta-row">
    ${project.url ? `<a class="btn small primary" href="${project.url}" target="_blank" rel="me noreferrer">Open ${escapeHtml(project.name)}</a>` : ''}
    <a class="btn small${project.url ? '' : ' primary'}" href="${prefix}${project.page || `projects/${project.slug}.html`}">${escapeHtml(project.pageLabel || 'Project page')}</a>
  </div>
</article>`;
}

// Writing covers: a real figure (raster) is shown contain-fit; an SVG hero is
// inlined; a post with `cover: generated` gets a typographic cover built from
// the motif in the post's track colour.
function writingCover(post, prefix = '', className = 'media') {
  if (post.cover === 'generated' || !post.heroImage) {
    const initial = (post.title || '?').trim().charAt(0).toUpperCase();
    return `<div class="${className} cover" aria-hidden="true">${motifSvg({ width: 960, height: 480, lines: 7, dots: 8, seed: hashSeed(post.slug) })}<span class="cover-meta meta">${escapeHtml(post.label || tagLabels[post.kind] || post.kind)}</span><span class="cover-initial">${escapeHtml(initial)}</span></div>`;
  }
  return mediaHtml(post.heroImage, { alt: post.heroAlt || post.title, prefix, cover: post.heroFit === 'cover', className });
}

function cardWriting(post, prefix = '') {
  const href = `${prefix}${post.url}`;
  return `<article class="card blog-card reveal filter-card" data-track="${escapeHtml(post.track || '')}" data-filter-item data-tags="${escapeHtml([post.kind, ...(post.topics || [])].join(','))}" data-search="${escapeHtml(searchText([post.title, post.summary, post.description, post.kind, ...(post.topics || [])]))}">
  ${writingCover(post, prefix)}
  <div class="blog-meta">${formatDate(post.date)} · ${escapeHtml(post.label || tagLabels[post.kind] || post.kind)}</div>
  <h3 class="blog-title"><a href="${href}">${escapeHtml(post.title)}</a></h3>
  <p class="blog-summary">${escapeHtml(post.summary || post.description)}</p>
  <div class="pill-row">${(post.topics || []).map((topic) => `<span class="pill">${escapeHtml(topic)}</span>`).join('')}</div>
  <span class="read" aria-hidden="true">Read the entry →</span>
</article>`;
}

function filterBar({ searchLabel, buttons, emptyMessage }) {
  return `<div class="filter-shell" data-filter-root>
  <div class="filter-bar">
    <label class="filter-search">
      <span class="filter-title">${escapeHtml(searchLabel)}</span>
      <input class="filter-input" type="search" placeholder="Search..." data-filter-search />
    </label>
    <div class="filters">
      ${buttons.map((button, index) => `<button class="filter-btn${index === 0 ? ' active' : ''}" type="button" data-filter-button data-filter-value="${escapeHtml(button.value)}">${escapeHtml(button.label)}</button>`).join('')}
    </div>
    <div class="filter-count" data-filter-count></div>
  </div>
  <div class="filter-empty notice" data-filter-empty hidden>${escapeHtml(emptyMessage)}</div>
</div>`;
}

function outputsSection({ includeIntro = false } = {}) {
  return `<section class="accent-cool">
    <h2 class="section-title reveal">Publications, talks, and public proof</h2>
    ${includeIntro ? '<p class="section-subtitle reveal">Papers, talk recordings, and official University of Florida coverage connected to the projects above.</p>' : ''}
    <div class="grid two">
      <article class="card reveal">
        <div class="archive-ledger-label">Preprint</div>
        <h3>Plato's Cave: A Human-Centered Research Verification System</h3>
        <p>March 2026 · arXiv</p>
        <p>This preprint documents the Plato's Cave system for structured claims, agent-based verification, and human-centered research review.</p>
        <div class="cta-row">
          <a class="btn primary" href="https://arxiv.org/abs/2603.23526" target="_blank" rel="noreferrer">Open paper</a>
          <a class="btn" href="projects/platos-cave.html">Related project</a>
        </div>
      </article>
      <article class="card reveal">
        <div class="archive-ledger-label">Research identity</div>
        <h3>Persistent profiles</h3>
        <p>ORCID, Google Scholar, and the CV provide the shortest verification path for academic visitors.</p>
        <div class="cta-row">
          <a class="btn primary" href="https://scholar.google.com/citations?user=v5_9hm8AAAAJ&amp;hl=en" target="_blank" rel="me noreferrer">Google Scholar</a>
          <a class="btn" href="https://orcid.org/0009-0004-0487-0086" target="_blank" rel="me noreferrer">ORCID</a>
          <a class="btn" href="cv.html">CV</a>
        </div>
      </article>
      <article class="card reveal">
        <div class="archive-ledger-label">Talk</div>
        <h3>Foundations of Signal Processing</h3>
        <p>2025 · UF Data Science &amp; Informatics · DSI Spring Symposium</p>
        <p>Public signal-processing workshop recording connected to IEEE SPS at UF.</p>
        <div class="cta-row">
          <a class="btn primary" href="https://www.youtube.com/watch?v=yuJaMaA18js" target="_blank" rel="noreferrer">Open video</a>
          <a class="btn" href="projects/sps-curriculum-workshops.html">Workshop project</a>
        </div>
      </article>
      <article class="card reveal">
        <div class="archive-ledger-label">Official coverage</div>
        <h3>UF coverage and recognition</h3>
        <p>University pages connect the work to UF AI, UF ECE, and public award context.</p>
        <div class="cta-row">
          <a class="btn primary" href="https://ai.ufl.edu/ai-university/ai-faculty-awards/" target="_blank" rel="noreferrer">UF AI award listing</a>
          <a class="btn" href="https://ece.ufl.edu/2025/11/10/uf-student-hackers-enter-platos-cave-for-first-place-win/" target="_blank" rel="noreferrer">UF ECE news</a>
        </div>
      </article>
    </div>
  </section>`;
}

// Inline an SVG diagram file so it inherits the page's theme tokens
// (currentColor + CSS custom properties) instead of being isolated in an <img>.
const svgCache = new Map();
function inlineSvg(file) {
  if (!svgCache.has(file)) {
    try {
      let svg = readFileSync(path.join(root, file), 'utf8').trim();
      svg = svg.replace(/<\?xml[^>]*\?>\s*/i, '').replace(/<!DOCTYPE[^>]*>\s*/i, '');
      const scopeId = `svg-${hashSeed(file).toString(36)}`;
      if (file.includes('/diagrams/')) {
        // House diagrams: the page stylesheet owns their styling (tokens for
        // both themes), so drop any embedded <style>.
        svg = svg.replace(/<style[\s\S]*?<\/style>/gi, '');
      } else {
        // Other inlined SVGs (writing illustrations) may carry their own
        // <style>; scope every selector to this instance so rules cannot leak
        // into other inlined SVGs on the same page.
        svg = svg.replace(/<style([^>]*)>([\s\S]*?)<\/style>/gi, (m, attrs, css) => {
          const scoped = css.replace(/([^{}]+)\{/g, (rule, selectors) => {
            if (/^\s*@/.test(selectors)) return rule;
            return `${selectors.split(',').map((s) => `#${scopeId} ${s.trim()}`).join(', ')}{`;
          });
          return `<style${attrs}>${scoped}</style>`;
        });
      }
      svg = svg.replace(/<svg\b([^>]*)>/i, (match, attrs) => {
        let a = attrs.replace(/\s(width|height)="[^"]*"/gi, '');
        if (/\bclass="/.test(a)) a = a.replace(/class="([^"]*)"/, (m, c) => (c.split(/\s+/).includes('diagram') ? m : `class="diagram ${c}"`));
        else a += ' class="diagram"';
        if (!/\sid="/.test(a)) a += ` id="${scopeId}"`;
        else a = a.replace(/\sid="[^"]*"/, ` id="${scopeId}"`);
        return `<svg${a}>`;
      });
      svgCache.set(file, svg);
    } catch {
      console.warn(`[build] missing svg diagram: ${file}`);
      svgCache.set(file, '');
    }
  }
  return svgCache.get(file);
}

function figureHtml(figure) {
  if (!figure) return '';
  let media = '';
  if (figure.svgFile) {
    media = `<div class="figure-svg" role="img" aria-label="${escapeHtml(figure.alt || figure.caption || '')}">${inlineSvg(figure.svgFile)}</div>`;
  } else if (figure.img) {
    media = imgTag(figure.img, { className: 'figure-img', alt: figure.alt || figure.caption || '' });
  }
  if (!media) return '';
  return `<figure class="writeup-figure">${media}${figure.caption ? `<figcaption>${inlineMarkdown(figure.caption)}</figcaption>` : ''}</figure>`;
}

// Long-form narrative write-up for a project page (Q&A-style sections, inline
// figures, FAQ, optional citation). Rendered only when details.writeup is present.
function writeupHtml(details) {
  const w = details.writeup;
  if (!w) return '';
  const parts = [];
  const sections = (w.sections || [])
    .map((section) => {
      const body = (section.body || []).map((paragraph) => `<p>${inlineMarkdown(paragraph)}</p>`).join('');
      const bullets = Array.isArray(section.bullets) && section.bullets.length
        ? `<ul class="writeup-list">${section.bullets.map((item) => `<li>${inlineMarkdown(item)}</li>`).join('')}</ul>`
        : '';
      const breakdown = Array.isArray(section.breakdown) && section.breakdown.length
        ? `<dl class="breakdown">${section.breakdown.map((row) => `<div class="breakdown-row"><dt>${inlineMarkdown(row.label)}</dt><dd>${inlineMarkdown(row.text)}</dd></div>`).join('')}</dl>`
        : '';
      return `<h2 class="project-section-title">${inlineMarkdown(section.heading)}</h2>${body}${bullets}${breakdown}${figureHtml(section.figure)}`;
    })
    .join('\n');
  if (sections) {
    parts.push(`<article class="card reveal prose-card writeup">${w.lead ? `<p class="writeup-lead">${inlineMarkdown(w.lead)}</p>` : ''}${sections}</article>`);
  }
  if (Array.isArray(w.faq) && w.faq.length) {
    parts.push(`<article class="card reveal"><h2 class="project-section-title">FAQ</h2><div class="faq">${w.faq.map((item) => `<details class="faq-item"><summary>${inlineMarkdown(item.q)}</summary><div class="faq-body"><p>${inlineMarkdown(item.a)}</p></div></details>`).join('')}</div></article>`);
  }
  if (w.citation) {
    parts.push(`<article class="card reveal"><h2 class="project-section-title">Cite this work</h2><pre class="cite-block"><code>${escapeHtml(w.citation)}</code></pre></article>`);
  }
  return parts.join('\n');
}

function faqSchema(details, id) {
  const faq = details.writeup && details.writeup.faq;
  if (!Array.isArray(faq) || !faq.length) return [];
  return [{
    '@type': 'FAQPage',
    '@id': id,
    mainEntity: faq.map((item) => ({
      '@type': 'Question',
      name: item.q,
      acceptedAnswer: { '@type': 'Answer', text: item.a }
    }))
  }];
}

async function writePage(outputPath, content) {
  // The read must happen before the write. sitemap.xml is generated at the end
  // of main(), by which point every page on disk already equals what this build
  // produced -- comparing there would mark everything unchanged forever and
  // freeze all 36 dates permanently while still passing CI.
  let previous = null;
  try {
    previous = await fs.readFile(path.join(root, outputPath), 'utf8');
  } catch {}
  pageChanged.set(outputPath, previous !== content);
  await fs.mkdir(path.dirname(path.join(root, outputPath)), { recursive: true });
  await fs.writeFile(path.join(root, outputPath), content);
}

function lastmodFor(outputPath) {
  const carried = previousLastmod.get(canonicalFor(outputPath));
  return pageChanged.get(outputPath) === false && carried ? carried : nowIso;
}

async function main() {
  const [physicsData, cnelData, spsData, awardsData, photographyData, writing] = await Promise.all([
    loadJson('data/physics_projects.json'),
    loadJson('data/cnel_projects.json'),
    loadJson('data/sps_projects.json'),
    loadJson('data/awards.json'),
    loadJson('data/photography.json'),
    loadWriting()
  ]);
  const archive = await loadJson('data/research_archive.json');
  const aboutData = await loadJson('data/about.json');

  const projects = [
    ...physicsData.items.map((item) => ({ ...item, track: 'physics' })),
    ...cnelData.items.map((item) => ({ ...item, track: 'cnel' })),
    ...spsData.items.map((item) => ({ ...item, track: 'sps' }))
  ];
  const featuredProjects = projects.filter((item) => item.featured).slice(0, 4);
  const trackBySlug = new Map(projects.map((item) => [item.slug, item.track]));
  for (const post of writing) {
    post.track = (post.relatedProjects || []).map((slug) => trackBySlug.get(slug)).find(Boolean) || '';
  }
  const personalProjects = [
    {
      name: 'Ora',
      slug: 'ora',
      icon: 'assets/img/projects/ora-mark.webp',
      url: 'https://oracoach.app/',
      label: 'Co-founded app',
      description: 'A local-first training and progress app for lifters: fast set logging, a coach that drafts one change with its confidence, and a biomechanics research spine beside the app.'
    },
    {
      name: 'Gradus',
      slug: 'gradus',
      icon: 'assets/img/projects/gradus-icon.webp',
      url: 'https://gradus.raulv.dev/',
      label: 'Independent app',
      description: 'A reasoning-mastery platform for rigorous STEM courses: attempt a problem, get a deterministic diagnosis of the exact idea you missed, repair the gap, and prove it in a new context.'
    },
    {
      name: 'Avatar',
      slug: 'avatar',
      url: null,
      page: 'avatar/',
      pageLabel: 'Play with my avatar',
      label: 'Hackathon project',
      description: 'A 3-D Gaussian-splat avatar of me, built from two phone videos: drag to turn it and make it wave, squat, or do jumping jacks it was never filmed doing.'
    },
    {
      name: 'Media Cull Suite',
      slug: 'media-cull-suite',
      url: null,
      label: 'Photography tooling',
      description: 'Local-first photo and video culling that ranks a shoot, learns my taste, and feeds a capture recipe back to the camera.'
    }
  ];

  // About-page mark strip: only the three organisations the card's own prose
  // already names. "Affiliations" is itself a claim of formal association, so
  // nothing goes here that the page does not already claim in words.
  const affiliationMarks = [
    { name: 'SmartDATA Lab, University of Florida', logo: 'assets/img/orgs/smartdata-lab.webp', ground: 'own' },
    { name: 'Computational NeuroEngineering Lab, University of Florida', logo: 'assets/img/orgs/cnel.webp' },
    { name: 'IEEE Signal Processing Society at the University of Florida', logo: 'assets/img/orgs/ieee-sps.webp' }
  ];

  const pageCtx = { site, escapeHtml, imgTag, orgList, affiliationMarks, motifSvg, about: aboutData, awards: awardsData, projects, writing };

  await writePage('about.html', pageShell({
    outputPath: 'about.html',
    title: 'About Raul Valle | Background, Education, and Research Approach',
    description: 'Background, education, and research approach of Raul Valle: CFD surrogate modeling in the SmartDATA Lab and neuroengineering work at the University of Florida.',
    pageType: 'ProfilePage',
    main: aboutPage(pageCtx)
  }));

  await writePage('cv.html', pageShell({
    outputPath: 'cv.html',
    title: 'Curriculum Vitae | Raul Valle',
    description: 'Curriculum vitae for Raul Valle: education, research experience in the SmartDATA Lab, CNEL, and IEEE SPS at UF, publications, talks, recognition, and skills.',
    pageType: 'WebPage',
    main: cvPage(pageCtx)
  }));

  await writePage('contact.html', pageShell({
    outputPath: 'contact.html',
    title: 'Contact Raul Valle',
    description: 'How to contact Raul Valle, plus public profiles and official University of Florida references.',
    pageType: 'ContactPage',
    main: contactPage(pageCtx)
  }));

  // NeuRev Review: a landing page plus the review app itself (vendored verbatim from NeuRev-Workbench, noindex).
  await writePage('neurev/review/index.html', pageShell({
    outputPath: 'neurev/review/index.html',
    title: 'NeuRev Review: label calcium events in your browser | Raul Valle',
    description: 'NeuRev Review is a browser tool for labelling calcium events in zebrafish light-sheet recordings: decide ranked candidate clips one at a time, privately, at your own pace.',
    pageType: 'WebPage',
    main: neurevReviewPage({ imgTag, prefix: prefixFor('neurev/review/index.html') })
  }));
  await writePage('avatar/index.html', pageShell({
    outputPath: 'avatar/index.html',
    title: 'Avatar: a 3-D Gaussian avatar from two phone videos | Raul Valle',
    description: 'Play with a 3-D avatar of Raul Valle built from two phone videos with Gaussian Shell Maps: turn it, and make it wave, squat, or do jumping jacks it was never filmed doing.',
    pageType: 'WebPage',
    main: avatarPage({ prefix: prefixFor('avatar/index.html') })
  }));
  await writePage('avatar/capture/index.html', pageShell({
    outputPath: 'avatar/capture/index.html',
    title: 'Recording guide: filming a 3-D avatar with one camera | Raul Valle',
    description: 'Step-by-step protocol for filming a person for a 3-D Gaussian avatar with one phone and a helper: settings, checkerboard calibration, orbits, moves and measurements.',
    pageType: 'WebPage',
    main: capturePage({ prefix: prefixFor('avatar/capture/index.html') })
  }));
  await writePage('neurev/review/app.html', readFileSync(path.join(root, 'vendor/neurev-review/app.html.vendored'), 'utf8'));

  await writePage('publications.html', `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Publications Have Moved | Raul Valle</title>
  <meta name="description" content="Publications, talks, and public references for Raul Valle now live with the research overview." />
  <meta name="robots" content="noindex, follow" />
  <link rel="canonical" href="${site.siteUrl}/research.html" />
  <link rel="icon" href="assets/img/favicon.svg" type="image/svg+xml" />
  <script>(function(){var d=document.documentElement;d.classList.add('js');var t=null;try{t=localStorage.getItem('theme');}catch(e){}if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)t='dark';if(t==='dark')d.setAttribute('data-theme','dark');})();</script>
  <link rel="stylesheet" href="assets/css/styles.css" />
</head>
<body>
  ${nav('publications.html')}
  <main id="main">
    <div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Moved</div>
        <h1 class="h1">Publications now live with the research overview</h1>
        <p class="lead">Papers, talks, and official coverage are collected on the research page so projects and outputs stay connected.</p>
        <div class="cta-row">
          <a class="btn primary" href="research.html">Open research</a>
          <a class="btn" href="cv.html">Open CV</a>
        </div>
      </section>
    </div>
  </main>
  ${footer('publications.html')}
  <script src="assets/js/site.js"></script>
</body>
</html>`);

  await writePage('index.html', pageShell({
    outputPath: 'index.html',
    title: 'Raul Valle | Machine Learning for Physical and Neural Systems',
    description: 'Research site for Raul Valle, a UF Ph.D. student building CFD surrogate models in the SmartDATA Lab and machine-learning systems for neural imaging.',
    image: `${site.siteUrl}/assets/img/me/Raul_me.webp`,
    main: `<div class="container">
      <section class="page-hero archive-hero reveal" data-track="physics">
        <div class="hero-motif" aria-hidden="true">${motifSvg({ width: 1160, height: 520, lines: 9, dots: 11, seed: 20260907 })}</div>
        <div class="archive-hero-main">
          <div class="kicker">Raul Valle · University of Florida</div>
          <h1 class="h1">Machine learning for <em>physical</em> and <em>neural</em> systems.</h1>
          <p class="lead">I build machine-learning systems for hard physical and biological data: surrogate models for computational fluid dynamics in the SmartDATA Lab, event detection and source separation for neural imaging, and the research software that keeps experiments honest. I am a Ph.D. student in Electrical and Computer Engineering at the University of Florida.</p>
          <div class="cta-row">
            <a class="btn primary" href="research.html">Research and publications</a>
            <a class="btn" href="cv.html">Curriculum vitae</a>
            <a class="btn text" href="contact.html">Get in touch</a>
          </div>
        </div>
        <figure class="hero-portrait reveal">
          ${imgTag('assets/img/me/portrait-680.webp', { alt: 'Raul Valle with Jensen Huang at the Malachowsky Hall grand opening, University of Florida', eager: true })}
        </figure>
      </section>

      ${sectionHead({ eyebrow: 'Research', title: 'Featured projects', subtitle: 'The highest-signal project pages that explain what I am building and why it matters.' })}
      <div class="grid two">
        ${featuredProjects.map((project) => cardProject(project)).join('')}
      </div>

      ${sectionHead({ eyebrow: 'Elsewhere', title: 'Personal projects', subtitle: 'Software I build outside the lab: apps with their own public homes and tools for my own work.', track: 'sps' })}
      <div class="grid three">
        ${personalProjects.map((project) => markCard(project)).join('')}
      </div>

      ${sectionHead({ eyebrow: 'Writing', title: 'Latest entry and profiles' })}
      <div class="grid two">
        ${writing.length ? cardWriting(writing[0]) : ''}
        <article class="card reveal">
          <div class="archive-ledger-label">Elsewhere</div>
          <h3>Papers, code, and coverage</h3>
          <p>Citations, code, and the official University of Florida references for this work.</p>
          <dl class="kv kv-links">
            <div class="kv-row"><dt class="kv-key">Citations</dt><dd class="kv-val"><a href="https://scholar.google.com/citations?user=v5_9hm8AAAAJ&amp;hl=en" target="_blank" rel="me noreferrer">Google Scholar</a> · <a href="https://orcid.org/0009-0004-0487-0086" target="_blank" rel="me noreferrer">ORCID</a></dd></div>
            <div class="kv-row"><dt class="kv-key">Code</dt><dd class="kv-val"><a href="https://github.com/Jibby2k1" target="_blank" rel="me noreferrer">GitHub</a></dd></div>
            <div class="kv-row"><dt class="kv-key">University</dt><dd class="kv-val"><a href="https://ai.ufl.edu/ai-university/ai-faculty-awards/" target="_blank" rel="noreferrer">UF AI award listing</a> · <a href="https://ece.ufl.edu/2025/11/10/uf-student-hackers-enter-platos-cave-for-first-place-win/" target="_blank" rel="noreferrer">UF ECE news</a></dd></div>
            <div class="kv-row"><dt class="kv-key">Talks</dt><dd class="kv-val"><a href="https://www.youtube.com/watch?v=yuJaMaA18js" target="_blank" rel="noreferrer">Foundations of Signal Processing (video)</a></dd></div>
            <div class="kv-row"><dt class="kv-key">Chapter</dt><dd class="kv-val"><a href="https://ieee-sps-uf.raulv.dev/" target="_blank" rel="noreferrer">IEEE SPS @ UF</a></dd></div>
          </dl>
        </article>
      </div>
    </div>`,
    schemaExtras: [{
      '@type': 'ItemList',
      '@id': `${site.siteUrl}/#featured`,
      itemListElement: featuredProjects.map((item, index) => ({
        '@type': 'ListItem',
        position: index + 1,
        item: {
          '@type': 'CreativeWork',
          name: item.title,
          url: `${site.siteUrl}/projects/${item.slug}.html`
        }
      }))
    }, {
      '@type': 'ItemList',
      '@id': `${site.siteUrl}/#personal-projects`,
      name: 'Personal projects',
      itemListElement: personalProjects.map((item, index) => ({
        '@type': 'ListItem',
        position: index + 1,
        item: {
          '@type': 'CreativeWork',
          name: item.name,
          url: item.url || `${site.siteUrl}/${item.page || `projects/${item.slug}.html`}`,
          description: item.description
        }
      }))
    }]
  }));

  await writePage('research.html', pageShell({
    outputPath: 'research.html',
    title: 'Raul Valle Research | Projects, Publications, and Public Proof',
    description: 'Research overview for Raul Valle at UF: CFD surrogate modeling in the SmartDATA Lab, CNEL neuroengineering projects, IEEE SPS work, publications, and talks.',
    pageType: 'CollectionPage',
    image: `${site.siteUrl}/assets/img/projects/HLDS_Inf.png`,
    imageAlt: 'Research visual for Raul Valle',
    // The preprint is displayed on this page as visible text; this is the
    // machine-readable form of the same claim.
    schemaExtras: publicationSchema(),
    main: `<div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Research overview</div>
        <h1 class="h1">Research, publications, and public proof</h1>
        <p class="lead">My current research builds machine-learning surrogates for physics simulation in the SmartDATA Lab, alongside neuroengineering work in CNEL and engineering, workshop, and prototype work through IEEE SPS at UF. The common thread is modeling that remains useful when the data is noisy, the physics is unforgiving, and the deployment constraints are real.</p>
      </section>

      <div class="grid three grid-gap">
        ${Object.entries(trackMeta).map(([key, track]) => `<article class="card track-card reveal" data-track="${key}">
          <div class="meta"><span class="track">${track.label}</span></div>
          <h3><a href="${track.slug}">${track.name}</a></h3>
          <p>${track.description}</p>
          <span class="read" aria-hidden="true">Open the track →</span>
        </article>`).join('')}
      </div>
      <p class="archive-pointer reveal">Looking for how the work got here? The <a href="research-archive.html">research archive</a> keeps a dated record of each project: what was tried, why, and what it showed.</p>

      <section class="accent-amber">
        <h2 class="section-title reveal">Featured project pages</h2>
        <p class="section-subtitle reveal">Canonical project pages with collaborators, scope, and related work.</p>
        <div class="grid two">
          ${featuredProjects.map((project) => cardProject(project)).join('')}
        </div>
      </section>

      ${outputsSection({ includeIntro: true })}

      <section class="accent-cool">
        <h2 class="section-title reveal">Writing connected to the work</h2>
        <p class="section-subtitle reveal">Short public notes that explain what I care about, what I am learning, and where the research is moving.</p>
        <div class="grid three">
          ${writing.slice(0, 3).map((post) => cardWriting(post)).join('')}
        </div>
        <div class="cta-row">
          <a class="btn primary" href="blog.html">Open writing archive</a>
        </div>
      </section>
    </div>`
  }));

  for (const [key, track] of Object.entries(trackMeta)) {
    const items = projects.filter((item) => item.track === key);
    const buttons = [
      { value: 'all', label: 'All projects' },
      ...uniqueTags(items).map((tag) => ({ value: tag, label: tag }))
    ];
    await writePage(track.slug, pageShell({
      outputPath: track.slug,
      title: `${track.name} | Raul Valle`,
      description: track.description,
      pageType: 'CollectionPage',
      image: `${site.siteUrl}/${items[0]?.img || 'assets/img/me/Raul_me.webp'}`,
      imageAlt: `${track.name} visual`,
      main: `<div class="container">
        <section class="page-hero reveal" data-track="${key}">
          <div class="kicker">${track.kicker}</div>
          <h1 class="h1">${track.name}</h1>
          <p class="lead">${track.description}</p>
          ${track.links ? `<div class="cta-row">${track.links.map((link) => `<a class="btn" href="${link.href}">${link.label}</a>`).join('')}</div>` : ''}
        </section>
        ${filterBar({
          searchLabel: `Search ${track.label} work`,
          buttons,
          emptyMessage: 'No projects match that filter yet.'
        })}
        <section class="accent-mint">
          <div class="grid two filter-grid" data-filter-grid>
            ${items.map((project) => cardProject(project)).join('')}
          </div>
        </section>
      </div>`,
      schemaExtras: [
      {
        '@type': 'ItemList',
        '@id': `${site.siteUrl}/${track.slug}#itemlist`,
        itemListElement: items.map((item, index) => ({
          '@type': 'ListItem',
          position: index + 1,
          item: {
            '@type': 'CreativeWork',
            name: item.title,
            url: `${site.siteUrl}/projects/${item.slug}.html`
          }
        }))
      }]
    }));
  }

  // Research archive: a dated record of each track's work, kept in
  // data/research_archive.json. Entries carry methods and qualitative outcomes
  // only -- numbers must already be public elsewhere on the site.
  const archiveStatus = { finished: 'Done', superseded: 'Superseded', ongoing: 'Ongoing', paused: 'Paused' };
  const monthName = (ym) => new Date(`${ym}-01T00:00:00Z`).toLocaleDateString('en-US', { month: 'long', year: 'numeric', timeZone: 'UTC' });
  const entryDate = (d) => (d.length > 7
    ? new Date(`${d}T00:00:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })
    : 'During the month');
  const archiveTracks = Object.entries(archive.tracks).map(([key, meta]) => {
    const entries = archive.entries.filter((e) => e.track === key).sort((a, b) => a.date.localeCompare(b.date));
    const months = [...new Set(entries.map((e) => e.date.slice(0, 7)))];
    return { key, meta, entries, months };
  });
  await writePage('research-archive.html', pageShell({
    outputPath: 'research-archive.html',
    title: 'Research Archive | Raul Valle',
    description: archive.description,
    pageType: 'CollectionPage',
    main: `<div class="container">
      <section class="page-hero reveal">
        <nav class="breadcrumbs arc-crumbs" aria-label="Breadcrumb"><a href="research.html">Research</a> / Archive</nav>
        <div class="kicker">Research archive</div>
        <h1 class="h1">${escapeHtml(archive.heading)}</h1>
        <p class="lead">${escapeHtml(archive.lead)}</p>
        <p class="archive-note">${escapeHtml(archive.note)}</p>
      </section>
      ${archiveTracks.map(({ key, meta, entries, months }) => `<section class="arc-track" id="${key}" data-track="${key}">
        <div class="arc-track-head reveal">
          <div class="kicker">${escapeHtml(trackMeta[key].label)} · ${escapeHtml(meta.span)}</div>
          <h2 class="section-title">${escapeHtml(meta.heading)}</h2>
          <p class="section-subtitle">${escapeHtml(meta.intro)}</p>
          ${(meta.links || []).length ? `<div class="cta-row">${meta.links.map((link) => `<a class="btn" href="${link.href}">${escapeHtml(link.label)}</a>`).join('')}</div>` : ''}
        </div>
        ${months.map((ym) => `<div class="arc-month">
          <h3 class="arc-month-label"><time datetime="${ym}">${monthName(ym)}</time></h3>
          <ol class="arc-list">
            ${entries.filter((e) => e.date.startsWith(ym)).map((e) => `<li class="arc-entry${e.importance >= 4 ? ' arc-major' : ''}">
              <div class="arc-when"><time datetime="${e.date}">${entryDate(e.date)}</time><span class="arc-status arc-${e.status}">${archiveStatus[e.status]}</span></div>
              <div class="arc-body">
                <h4 class="arc-title">${escapeHtml(e.title)}</h4>
                <p>${escapeHtml(e.summary)}</p>
                ${e.learned ? `<p class="arc-learned"><span>What it showed</span> ${escapeHtml(e.learned)}</p>` : ''}
                ${(e.links || []).length ? `<p class="arc-links">${e.links.map((link) => `<a href="${link.href}"${/^https?:/.test(link.href) ? ' target="_blank" rel="noreferrer"' : ''}>${escapeHtml(link.label)}</a>`).join('')}</p>` : ''}
              </div>
            </li>`).join('')}
          </ol>
        </div>`).join('')}
      </section>`).join('')}
    </div>`
  }));

  await writePage('blog.html', pageShell({
    outputPath: 'blog.html',
    title: 'Raul Valle Writing | Research Journal, Paper Notes, and Commentary',
    description: 'Public writing by Raul Valle: paper notes, research journal entries, and state-of-research commentary on signal processing, machine learning, and neuroengineering.',
    pageType: 'CollectionPage',
    image: `${site.siteUrl}/${writing[0]?.heroImage || 'assets/img/me/Raul_me.webp'}`,
    imageAlt: 'Raul Valle writing archive',
    main: `<div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Writing and commentary</div>
        <h1 class="h1">A public research journal</h1>
        <p class="lead">Paper reactions, research notes, hardware lessons, and commentary on what seems important or overhyped in the current research landscape.</p>
      </section>
      ${filterBar({
        searchLabel: 'Search writing',
        buttons: [
          { value: 'all', label: 'All entries' },
          { value: 'research-journal', label: 'Research journal' },
          { value: 'paper-note', label: 'Paper notes' },
          { value: 'state-of-research', label: 'State of research' }
        ],
        emptyMessage: 'No writing entries match that filter yet.'
      })}
      <section class="accent-mint">
        <div class="grid three filter-grid" data-filter-grid>
          ${writing.map((post) => cardWriting(post)).join('')}
        </div>
      </section>
    </div>`,
    schemaExtras: [{
      '@type': 'ItemList',
      '@id': `${site.siteUrl}/blog.html#itemlist`,
      itemListElement: writing.map((post, index) => ({
        '@type': 'ListItem',
        position: index + 1,
        item: {
          '@type': 'BlogPosting',
          headline: post.title,
          url: `${site.siteUrl}/${post.url}`
        }
      }))
    }]
  }));

  const projectMap = new Map(projects.map((project) => [project.slug, project]));
  for (const project of projects) {
    const relatedWriting = writing.filter((post) => (post.relatedProjects || []).includes(project.slug));
    const track = trackMeta[project.track];
    const details = project.details || {};
    const siblings = projects.filter((item) => item.track === project.track);
    const position = siblings.findIndex((item) => item.slug === project.slug);
    const prevProject = siblings[(position - 1 + siblings.length) % siblings.length];
    const nextProject = siblings[(position + 1) % siblings.length];
    const relatedProjects = projects
      .filter((item) => item.slug !== project.slug)
      .map((item) => ({
        item,
        shared: (item.tags || []).filter((tag) => (project.tags || []).includes(tag)).length
      }))
      .filter((entry) => entry.shared > 0)
      .sort((a, b) => b.shared - a.shared)
      .slice(0, 2)
      .map((entry) => entry.item);
    await writePage(`projects/${project.slug}.html`, pageShell({
      outputPath: `projects/${project.slug}.html`,
      title: `${project.title} | Raul Valle Research Project`,
      description: project.desc || project.subtitle,
      image: `${site.siteUrl}/${project.img}`,
      imageAlt: project.imgAlt || project.title,
      main: `<div class="container">
        <section class="page-hero reveal" data-track="${project.track}">
          <nav class="breadcrumbs" aria-label="Breadcrumb"><a href="../research.html">Research</a> / <a href="../${track.slug}">${track.name}</a></nav>
          ${isMark(project.img) ? `<div class="hero-mark mark">${imgTag(project.img, { alt: project.imgAlt || '', prefix: '../', eager: true })}</div>` : ''}
          <div class="kicker">${escapeHtml(project.kicker || track.label)}</div>
          <h1 class="h1">${escapeHtml(project.title)}</h1>
          <p class="lead">${escapeHtml(project.subtitle || project.desc)}</p>
          ${details.status ? `<div class="meta hero-meta"><span class="track">Status</span> · ${escapeHtml(details.status)}</div>` : ''}
          ${(project.links || []).length ? `<div class="cta-row">${(project.links || []).map((link, index) => `<a class="btn${index === 0 ? ' primary' : ''}" href="${link.href}" target="_blank" rel="noreferrer">${escapeHtml(link.label)}</a>`).join('')}</div>` : ''}
          ${isMark(project.img) ? '' : mediaHtml(project.img, { alt: project.imgAlt || project.title, prefix: '../', cover: /cover|photo/.test(project.imgFit || ''), className: 'hero-media' })}
        </section>

        <section class="project-detail reveal" data-track="${project.track}">
          <div class="project-main">
            <article class="card reveal">
              <h2 class="project-section-title">Overview</h2>
              <p>${escapeHtml(project.desc || '')}</p>
              ${details.overview ? `<p>${escapeHtml(details.overview)}</p>` : ''}
            </article>
            ${writeupHtml(details)}
            ${Array.isArray(details.what_i_built) && details.what_i_built.length ? `<article class="card reveal"><h2 class="project-section-title">What I built</h2><ul>${details.what_i_built.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${Array.isArray(details.how_it_works) && details.how_it_works.length ? `<article class="card reveal"><h2 class="project-section-title">How it works</h2><ul>${details.how_it_works.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${Array.isArray(details.deliverables) && details.deliverables.length ? `<article class="card reveal"><h2 class="project-section-title">Deliverables</h2><ul>${details.deliverables.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${Array.isArray(details.organizations) && details.organizations.length ? `<article class="card reveal"><h2 class="project-section-title">Organizations connected to this work</h2>${orgList(details.organizations, { prefix: '../' })}<p class="org-disclaimer">Organization names and marks are the trademarks of their respective owners. Their appearance here does not imply endorsement of this site or its contents.</p></article>` : ''}
            ${relatedWriting.length ? `<article class="card reveal"><h2 class="project-section-title">Related writing</h2><div class="grid two">${relatedWriting.map((post) => `<a class="related-link" href="../${post.url}"><strong>${escapeHtml(post.title)}</strong><span>${escapeHtml(post.summary || post.description)}</span></a>`).join('')}</div></article>` : ''}
            ${relatedProjects.length ? `<article class="card reveal"><h2 class="project-section-title">Related projects</h2><div class="grid two">${relatedProjects.map((item) => `<a class="related-link" href="${item.slug}.html"><strong>${escapeHtml(item.title)}</strong><span>${escapeHtml(item.desc || item.subtitle || '')}</span></a>`).join('')}</div></article>` : ''}
            ${siblings.length > 1 ? `<nav class="project-pager reveal" aria-label="More ${track.name}">
              <a class="pager-link pager-prev" href="${prevProject.slug}.html"><span class="pager-label">← Previous</span><strong>${escapeHtml(prevProject.title)}</strong></a>
              <a class="pager-link pager-next" href="${nextProject.slug}.html"><span class="pager-label">Next →</span><strong>${escapeHtml(nextProject.title)}</strong></a>
            </nav>` : ''}
          </div>
          <div class="project-side">
            <article class="card reveal">
              <h2 class="project-section-title">Snapshot</h2>
              <div class="kv">
                ${project.meta ? `<div class="kv-row"><div class="kv-key">Track</div><div class="kv-val">${escapeHtml(project.meta)}</div></div>` : ''}
                ${details.status ? `<div class="kv-row"><div class="kv-key">Status</div><div class="kv-val">${escapeHtml(details.status)}</div></div>` : ''}
                ${(project.pills || []).length ? `<div class="kv-row"><div class="kv-key">Focus</div><div class="kv-val pill-row">${project.pills.map((pill) => `<span class="pill">${escapeHtml(pill)}</span>`).join('')}</div></div>` : ''}
              </div>
            </article>
            ${Array.isArray(details.stack) && details.stack.length ? `<article class="card reveal"><h2 class="project-section-title">Stack</h2><ul>${details.stack.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${Array.isArray(details.collaborators) && details.collaborators.length ? `<article class="card reveal"><h2 class="project-section-title">Collaborators</h2><ul>${details.collaborators.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${Array.isArray(details.glossary) && details.glossary.length ? `<article class="card reveal"><h2 class="project-section-title">Glossary</h2><dl class="glossary">${details.glossary.map((entry) => `<dt>${escapeHtml(entry.term)}</dt><dd>${escapeHtml(entry.definition)}</dd>`).join('')}</dl></article>` : ''}
          </div>
        </section>
      </div>`,
      schemaExtras: [
        {
          '@type': 'CreativeWork',
          '@id': `${site.siteUrl}/projects/${project.slug}.html#project`,
          url: `${site.siteUrl}/projects/${project.slug}.html`,
          name: project.title,
          headline: project.title,
          description: project.desc || project.subtitle,
          image: `${site.siteUrl}/${project.img}`,
          creator: { '@id': `${site.siteUrl}/#person` },
          keywords: [...(project.tags || []), ...(project.pills || [])]
        },
        {
          '@type': 'BreadcrumbList',
          itemListElement: [
            { '@type': 'ListItem', position: 1, name: 'Home', item: `${site.siteUrl}/` },
            { '@type': 'ListItem', position: 2, name: 'Research', item: `${site.siteUrl}/research.html` },
            { '@type': 'ListItem', position: 3, name: track.name, item: `${site.siteUrl}/${track.slug}` },
            { '@type': 'ListItem', position: 4, name: project.title, item: `${site.siteUrl}/projects/${project.slug}.html` }
          ]
        },
        ...faqSchema(details, `${site.siteUrl}/projects/${project.slug}.html#faq`)
      ]
    }));

    // Retired slugs. A project that was renamed keeps its old URL alive as a
    // generated "moved" stub rather than a hand-written file: noindex so it
    // never competes with the real page, follow so any inbound link's value
    // still reaches it, and canonical pointing at the current slug. Aliases are
    // deliberately kept out of sitemapUrls -- a sitemap is a list of pages you
    // want indexed, and check-seo.mjs fails the build if a noindex page appears
    // there.
    for (const alias of project.aliases || []) {
      await writePage(`projects/${alias}.html`, `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Moved: ${escapeHtml(project.title)} | Raul Valle</title>
  <meta name="description" content="This project moved to a new URL. ${escapeHtml(project.desc || project.subtitle || '')}" />
  <meta name="robots" content="noindex, follow, max-image-preview:large" />
  <link rel="canonical" href="${site.siteUrl}/projects/${project.slug}.html" />
  <link rel="icon" href="../assets/img/favicon.svg" type="image/svg+xml" />
  <script>(function(){var d=document.documentElement;d.classList.add('js');var t=null;try{t=localStorage.getItem('theme');}catch(e){}if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)t='dark';if(t==='dark')d.setAttribute('data-theme','dark');})();</script>
  <link rel="stylesheet" href="../assets/css/styles.css" />
</head>
<body>
  ${nav(`projects/${alias}.html`)}
  <main id="main">
    <div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Moved</div>
        <h1 class="h1">This project has a new address</h1>
        <p class="lead">${escapeHtml(project.title)} now lives at a different URL. If you are not redirected automatically, follow the link below.</p>
        <div class="cta-row">
          <a class="btn primary" href="${project.slug}.html">${escapeHtml(project.title)}</a>
          <a class="btn" href="../research.html">Research overview</a>
        </div>
      </section>
    </div>
  </main>
  ${footer(`projects/${alias}.html`)}
  <script>window.location.replace("${project.slug}.html");</script>
  <script src="../assets/js/site.js" defer></script>
</body>
</html>
`);
    }
  }

  for (const post of writing) {
    const relatedProjects = post.relatedProjects.map((slug) => projectMap.get(slug)).filter(Boolean);
    await writePage(post.url, pageShell({
      outputPath: post.url,
      title: `${post.title} | Raul Valle Writing`,
      description: post.description,
      type: 'article',
      pageType: 'WebPage',
      image: `${site.siteUrl}/${post.heroImage}`,
      imageAlt: post.heroAlt || post.title,
      main: `<div class="container">
        <section class="page-hero reveal" data-track="${post.track || ''}">
          <nav class="breadcrumbs" aria-label="Breadcrumb"><a href="../blog.html">Writing</a></nav>
          <div class="kicker">${escapeHtml(post.label || tagLabels[post.kind] || post.kind)}</div>
          <h1 class="h1">${escapeHtml(post.title)}</h1>
          <p class="lead">${escapeHtml(post.description)}</p>
          <div class="meta hero-meta"><span class="track">${formatDate(post.date)}</span> · ${(post.topics || []).map((topic) => escapeHtml(topic)).join(' · ')}</div>
          ${writingCover(post, '../', 'hero-media')}
        </section>

        <section class="project-detail reveal" data-track="${post.track || ''}">
          <div class="project-main">
            <article class="card reveal prose-card">
              <h2 class="project-section-title">Entry</h2>
              ${post.bodyHtml}
            </article>
          </div>
          <div class="project-side">
            ${post.takeaways.length ? `<article class="card reveal"><h2 class="project-section-title">Key takeaways</h2><ul>${post.takeaways.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></article>` : ''}
            ${relatedProjects.length ? `<article class="card reveal"><h2 class="project-section-title">Related projects</h2><div class="stack-links">${relatedProjects.map((project) => `<a class="related-link" href="../projects/${project.slug}.html"><strong>${escapeHtml(project.title)}</strong><span>${escapeHtml(project.desc || project.subtitle)}</span></a>`).join('')}</div></article>` : ''}
          </div>
        </section>
      </div>`,
      schemaExtras: [
        {
          '@type': 'BlogPosting',
          '@id': `${site.siteUrl}/${post.url}#post`,
          headline: post.title,
          description: post.description,
          datePublished: post.date,
          dateModified: post.date,
          author: { '@id': `${site.siteUrl}/#person` },
          publisher: { '@id': `${site.siteUrl}/#person` },
          image: `${site.siteUrl}/${post.heroImage}`,
          mainEntityOfPage: `${site.siteUrl}/${post.url}`,
          articleSection: post.label || tagLabels[post.kind] || post.kind,
          keywords: post.topics || []
        },
        {
          '@type': 'BreadcrumbList',
          itemListElement: [
            { '@type': 'ListItem', position: 1, name: 'Home', item: `${site.siteUrl}/` },
            { '@type': 'ListItem', position: 2, name: 'Writing', item: `${site.siteUrl}/blog.html` },
            { '@type': 'ListItem', position: 3, name: post.title, item: `${site.siteUrl}/${post.url}` }
          ]
        }
      ]
    }));
  }

  await writePage('awards.html', pageShell({
    outputPath: 'awards.html',
    title: 'Awards and Recognition | Raul Valle',
    description: 'Selected awards and recognitions connected to research, hackathons, and computing at the University of Florida.',
    pageType: 'CollectionPage',
    main: `<div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Recognition and milestones</div>
        <h1 class="h1">Awards</h1>
        <p class="lead">Selected awards tied to research, computing, and public-facing project work.</p>
      </section>
      <section class="accent-mint">
        <div class="grid three">
          ${awardsData.items.map((award) => `<article class="card reveal">
            ${award.img && award.img !== 'assets/img/placeholder.svg' ? imgTag(award.img, { className: 'card-img', alt: award.imgAlt || award.title }) : ''}
            <div class="meta">${escapeHtml(award.meta || '')}</div>
            <h3>${escapeHtml(award.title)}</h3>
            <p>${escapeHtml(award.desc)}</p>
          </article>`).join('')}
        </div>
      </section>
    </div>`
  }));

  const photoCollections = new Set(photographyData.items.map((item) => item.collection || 'Selected Work'));
  await writePage('photography.html', pageShell({
    outputPath: 'photography.html',
    title: 'Photography | Raul Valle',
    description: 'Selected photography by Raul Valle, presented as a secondary portfolio surface alongside research and writing.',
    pageType: 'CollectionPage',
    main: `<div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Secondary portfolio</div>
        <h1 class="h1">Selected photography</h1>
        <p class="lead">Photography stays on the site as a secondary surface: a visual archive that complements the research work without competing with it.</p>
      </section>
      <section class="accent-mint">
        <div class="photo-grid">
          ${photographyData.items.map((item, index) => `<figure class="photo-card reveal">
            <button class="photo-trigger" type="button" data-lightbox data-lightbox-index="${index}" data-full="${item.img}" data-title="${escapeHtml(item.title)}" data-caption="${escapeHtml(item.caption || '')}" aria-label="View ${escapeHtml(item.title)} at full size">
              ${imgTag(item.img.replace('-1600.webp', '-640.webp'), { className: 'photo-media', alt: item.imgAlt || item.title })}
            </button>
            <figcaption class="photo-copy">
              ${photoCollections.size > 1 ? `<div class="photo-category">${escapeHtml(item.collection || 'Selected Work')}</div>` : ''}
              <h3>${escapeHtml(item.title)}</h3>
              <p class="photo-caption">${escapeHtml(item.caption || '')}</p>
              <div class="photo-meta">${escapeHtml([item.location, item.year].filter((value) => value && !/TBD/i.test(value)).join(' · '))}</div>
            </figcaption>
          </figure>`).join('')}
        </div>
      </section>
    </div>`
  }));

  await writePage('project.html', `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Legacy Project Link | Raul Valle</title>
  <meta name="description" content="Legacy project route for Raul Valle. Use the canonical static project pages under /projects/ instead." />
  <meta name="robots" content="noindex, follow, max-image-preview:large" />
  <link rel="canonical" href="${site.siteUrl}/research.html" />
  <link rel="icon" href="assets/img/favicon.svg" type="image/svg+xml" />
  <script>(function(){var d=document.documentElement;d.classList.add('js');var t=null;try{t=localStorage.getItem('theme');}catch(e){}if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)t='dark';if(t==='dark')d.setAttribute('data-theme','dark');})();</script>
  <link rel="stylesheet" href="assets/css/styles.css" />
</head>
<body>
  ${nav('project.html')}
  <main id="main">
    <div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">Legacy route</div>
        <h1 class="h1">This project link has moved</h1>
        <p class="lead">Project pages now live under canonical static URLs in <code>/projects/</code>. If the redirect does not happen automatically, use the research index below.</p>
        <div class="cta-row">
          <a class="btn primary" href="research.html">Research overview</a>
          <a class="btn" href="research-cnel.html">CNEL projects</a>
          <a class="btn" href="research-sps.html">IEEE SPS projects</a>
        </div>
      </section>
    </div>
  </main>
  ${footer('project.html')}
  <script>
    (() => {
      const slug = new URLSearchParams(window.location.search).get('slug');
      if (slug) window.location.replace('projects/' + encodeURIComponent(slug) + '.html');
    })();
  </script>
  <script src="assets/js/site.js"></script>
</body>
</html>`);

  // GitHub Pages serves 404.html for any missing URL, at any path depth, so
  // every href/src here must be root-relative.
  await writePage('404.html', `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Page Not Found | ${site.name}</title>
  <meta name="description" content="This page does not exist on raulv.dev. Find research, writing, CV, and contact information from the links below." />
  <meta name="robots" content="noindex, follow" />
  <link rel="icon" href="/assets/img/favicon.svg" type="image/svg+xml" />
  <script>(function(){var d=document.documentElement;d.classList.add('js');var t=null;try{t=localStorage.getItem('theme');}catch(e){}if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)t='dark';if(t==='dark')d.setAttribute('data-theme','dark');})();</script>
  <link rel="stylesheet" href="/assets/css/styles.css" />
</head>
<body>
  <main id="main">
    <div class="container">
      <section class="page-hero reveal accent-cool">
        <div class="kicker">404</div>
        <h1 class="h1">This page does not exist</h1>
        <p class="lead">The link may be old or mistyped. Everything on this site is reachable from the pages below.</p>
        <div class="cta-row">
          <a class="btn primary" href="/index.html">Home</a>
          <a class="btn" href="/research.html">Research</a>
          <a class="btn" href="/blog.html">Writing</a>
          <a class="btn" href="/cv.html">CV</a>
          <a class="btn" href="/contact.html">Contact</a>
        </div>
      </section>
    </div>
  </main>
  <script src="/assets/js/site.js"></script>
</body>
</html>`);

  const sitemapUrls = [
    'index.html',
    'about.html',
    'cv.html',
    'contact.html',
    'research.html',
    ...Object.values(trackMeta).map((track) => track.slug),
    'research-archive.html',
    'blog.html',
    'awards.html',
    'photography.html',
    ...projects.map((project) => `projects/${project.slug}.html`),
    'neurev/review/index.html',
    'avatar/index.html',
    'avatar/capture/index.html',
    ...writing.map((post) => post.url)
  ];
  const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${sitemapUrls.map((page) => `
  <url>
    <loc>${canonicalFor(page)}</loc>
    <lastmod>${lastmodFor(page)}</lastmod>
  </url>`).join('')}
</urlset>`;
  await writePage('sitemap.xml', sitemap);

  const rss = `<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>${escapeHtml(site.name)} Writing</title>
    <link>${site.siteUrl}/blog.html</link>
    <atom:link href="${site.siteUrl}/rss.xml" rel="self" type="application/rss+xml" />
    <description>${escapeHtml(site.shortBio)}</description>
    ${writing.map((post) => `
    <item>
      <title>${escapeHtml(post.title)}</title>
      <link>${site.siteUrl}/${post.url}</link>
      <guid>${site.siteUrl}/${post.url}</guid>
      <pubDate>${new Date(`${post.date}T00:00:00Z`).toUTCString()}</pubDate>
      <description>${escapeHtml(post.description)}</description>
    </item>`).join('')}
  </channel>
</rss>`;
  await writePage('rss.xml', rss);
}

await main();
