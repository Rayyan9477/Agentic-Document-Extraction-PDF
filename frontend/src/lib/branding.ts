export const BRANDING = {
  productName: 'Veridoc',
  companyName: 'Veridoc',
  versionLabel: 'v3',
  metaDescription: 'Extract structured data from documents, with source links for extracted fields.',
  docsUrl: 'https://github.com/Rayyan9477/Agentic-Document-Extraction-PDF#readme',
};

export const MODE_LABELS = {
  auto: {
    label: 'Automatic detection',
    short: 'Auto',
    description: 'Detect the document profile automatically.',
    icon: '✦',
  },
  general: {
    label: 'General documents',
    short: 'General',
    description: 'Use general extraction for forms, documents, and scans.',
    icon: '▤',
  },
  healthcare: {
    label: 'Healthcare documents',
    short: 'Healthcare',
    description: 'Use the medical revenue cycle profile for claims and related documents.',
    icon: '✚',
  },
} as const;

export type ModeKey = keyof typeof MODE_LABELS;

const modeProfiles = {
  auto: null,
  general: 'generic-document',
  healthcare: 'medical-rcm',
} as const;

export function modeToProfileOverride(mode: ModeKey) {
  return modeProfiles[mode];
}
