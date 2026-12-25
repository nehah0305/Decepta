// What: This file implements the reportGenerator module in frontend/src/utils/reportGenerator.ts.
// How: It escapes dynamic strings and renders a clean printable HTML forensic audit document.
// Input: DetectionRecord containing verdict, confidence, reasons, and optional raw evidence.
// Output: Downloadable HTML report and print dialog trigger.

import type { DetectionRecord } from '../types'

const escapeHtml = (unsafe: string): string =>
  unsafe
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')

export const generateReportHTML = (analysis: DetectionRecord): string => {
  const isFake = analysis.verdict === 'DEEPFAKE' || analysis.result.includes('FAKE')
  const isAudio = analysis.fileType === 'audio'
  const formattedDate = new Date(analysis.createdAt).toLocaleDateString('en-US', {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZoneName: 'short',
  })

  const reasons =
    Array.isArray(analysis.reasons) && analysis.reasons.length
      ? analysis.reasons
      : [
          {
            category: isAudio ? 'Acoustic Cepstral Discontinuity' : 'Facial Boundary & Edge Blending',
            location: isAudio ? 'Mel-Frequency Sub-bands (MFCCs)' : 'Jawline & Outer Facial Margin',
            description: isAudio
              ? 'High cepstral velocity deviations characteristic of neural vocoders.'
              : 'Discontinuities and soft blending along the face swap boundary.',
            severity: 'High' as const,
          },
        ]

  const shapItems = Array.isArray(analysis.acousticShap) ? analysis.acousticShap : []
  const raw = analysis.raw || {}
  const formatPercent = (value?: number | null) =>
    typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : 'Not available'
  const formatNumber = (value?: number | null, digits = 2) =>
    typeof value === 'number' ? value.toFixed(digits) : 'Not available'
  const waveformDuration =
    analysis.waveform && typeof analysis.waveform.durationSeconds === 'number'
      ? `${analysis.waveform.durationSeconds.toFixed(2)} seconds`
      : 'Not available'
  const evidenceRows: Array<[string, string]> = isAudio
    ? [
        ['Audio duration', waveformDuration],
        ['Analyzed audio windows', `${analysis.segments}`],
        ['Synthetic probability', formatPercent(raw.pFake)],
        ['Model decision signal', raw.decision || 'Not available'],
        ['Waveform loud regions', `${analysis.waveform?.loudRegions?.length || 0}`],
      ]
    : [
        ['Analyzed face frames', `${analysis.segments}`],
        ['Final multimodal fake probability', formatPercent(raw.pFakeMultimodal)],
        ['Visual fake probability', formatPercent(raw.pFakeVisual)],
        ['Embedded audio fake probability', formatPercent(raw.pFakeAudio)],
        ['Fake frame fraction', formatPercent(raw.fakeFrameFraction)],
        ['Median frame probability', formatPercent(raw.medianFrameProb)],
        ['Maximum frame probability', formatPercent(raw.maxFrameProb)],
        ['Temporal frame difference (MSE)', formatNumber(raw.avgConsecutiveMse, 1)],
        ['Video resolution', raw.resolution || 'Not available'],
        [
          'Estimated bitrate',
          typeof raw.bitrateKbps === 'number' ? `${raw.bitrateKbps.toFixed(1)} kbps` : 'Not available',
        ],
        [
          'Compression/mobile indicator',
          raw.isCompressedMobile === undefined
            ? 'Not available'
            : raw.isCompressedMobile
            ? 'Detected'
            : 'Not detected',
        ],
      ]

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>DECEPTA Forensic Analysis Report - ${escapeHtml(analysis.id)}</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      color: #1d2128;
      background: #f4f2f2;
      padding: 40px;
      line-height: 1.55;
      font-size: 13px;
    }
    .report-card {
      max-width: 880px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #dedad9;
      border-radius: 10px;
      padding: 36px;
      position: relative;
    }
    .header-table {
      width: 100%;
      border-bottom: 1.5px solid #1d2128;
      padding-bottom: 18px;
      margin-bottom: 24px;
    }
    .logo-text {
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0.08em;
      color: #1d2128;
    }
    .meta-box {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
      background: #f4f2f2;
      border: 1px solid #dedad9;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 24px;
    }
    .meta-item { display: flex; flex-direction: column; gap: 2px; }
    .meta-label {
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      color: #6c737d;
      letter-spacing: 0.06em;
    }
    .meta-val { font-size: 13px; font-weight: 600; color: #1d2128; word-break: break-word; }
    .verdict-banner {
      padding: 18px 20px;
      border-radius: 8px;
      margin-bottom: 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .verdict-banner.fake { background: #fef2f2; border: 1.5px solid #d94848; color: #8c2323; }
    .verdict-banner.real { background: #e7f0f0; border: 1.5px solid #215e61; color: #18494c; }
    .verdict-title { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
    .verdict-desc { font-size: 12px; margin-top: 4px; }
    .section-header {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      margin: 26px 0 10px 0;
      color: #1d2128;
      border-bottom: 1px solid #dedad9;
      padding-bottom: 6px;
    }
    .reasons-table, .shap-table, .evidence-table {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 20px;
      font-size: 12px;
    }
    .reasons-table th, .shap-table th {
      background: #f4f2f2;
      padding: 8px 12px;
      text-align: left;
      font-weight: 700;
      text-transform: uppercase;
      font-size: 10px;
      color: #484f59;
      border: 1px solid #dedad9;
    }
    .reasons-table td, .shap-table td, .evidence-table td {
      padding: 9px 12px;
      border: 1px solid #dedad9;
      vertical-align: top;
    }
    .evidence-table td:first-child { width: 42%; background: #f4f2f2; color: #484f59; font-weight: 600; }
    .risk-badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
    }
    .risk-high { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }
    .risk-medium { background: #fff4e3; color: #b36200; border: 1px solid #ffd69c; }
    .risk-normal { background: #e7f0f0; color: #215e61; border: 1px solid #b4cecf; }
    .location-badge {
      font-family: monospace;
      font-size: 10px;
      background: #f4f2f2;
      padding: 2px 6px;
      border: 1px solid #dedad9;
      border-radius: 4px;
      display: inline-block;
    }
    .interpretation-box {
      background: #f4f2f2;
      border-left: 3px solid ${isFake ? '#d94848' : '#215e61'};
      padding: 14px;
      margin-bottom: 20px;
      font-size: 12px;
    }
    .footer-note {
      margin-top: 28px;
      padding-top: 14px;
      border-top: 1px solid #dedad9;
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      color: #6c737d;
      font-family: monospace;
    }
  </style>
</head>
<body>
  <div class="report-card">
    <table class="header-table">
      <tr>
        <td>
          <div class="logo-text">DECEPTA</div>
          <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b; font-weight: 600;">
            ${isAudio ? 'Acoustic Stream Forensic Audit Document' : 'Multimodal Forensic Audit Document'}
          </div>
        </td>
        <td style="text-align: right; font-family: monospace; font-size: 11px; color: #475569;">
          <div>REPORT ID: ${escapeHtml(analysis.id)}</div>
          <div>STATUS: ${escapeHtml(analysis.status.toUpperCase())}</div>
          <div>MODALITY: ${escapeHtml(analysis.fileType.toUpperCase())}</div>
        </td>
      </tr>
    </table>

    <div class="meta-box">
      <div class="meta-item">
        <span class="meta-label">Target Media File</span>
        <span class="meta-val">${escapeHtml(analysis.fileName)}</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">Audit Timestamp</span>
        <span class="meta-val">${escapeHtml(formattedDate)}</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">Analysis Scope</span>
        <span class="meta-val">${
          isAudio
            ? 'Audio waveform and acoustic behavior'
            : 'Visual frames, face geometry, temporal behavior, and embedded audio'
        }</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">Processing Summary</span>
        <span class="meta-val">${analysis.processingTime}s • ${analysis.segments} analyzed ${
          isAudio ? 'windows' : 'face frames'
        }</span>
      </div>
    </div>

    <div class="verdict-banner ${isFake ? 'fake' : 'real'}">
      <div>
        <div class="verdict-title">${
          isFake ? 'CLASSIFICATION: DEEPFAKE (MANIPULATED)' : 'CLASSIFICATION: GENUINE (AUTHENTIC)'
        }</div>
        <div class="verdict-desc">
          ${
            isFake
              ? `The analyzed file exhibits signals consistent with synthetic or manipulated content (${analysis.confidence}% confidence).`
              : `The analyzed file remains consistent with authentic ${
                  isAudio ? 'speech acoustics' : 'facial and temporal behavior'
                } (${analysis.confidence}% confidence).`
          }
        </div>
      </div>
      <div style="text-align: right; flex-shrink: 0;">
        <div style="font-size: 26px; font-weight: 700;">${analysis.confidence}%</div>
        <div style="font-size: 10px; text-transform: uppercase; font-weight: 700;">Confidence</div>
      </div>
    </div>

    <div class="section-header">1. File-Specific Detection Evidence</div>
    <p style="font-size: 11px; color: #475569; margin-bottom: 10px;">
      Measurements below describe the submitted file and the signals that contributed to its classification.
    </p>
    <table class="evidence-table">
      <tbody>
        ${evidenceRows
          .map(([label, value]) => `<tr><td>${escapeHtml(label)}</td><td><strong>${escapeHtml(value)}</strong></td></tr>`)
          .join('')}
      </tbody>
    </table>

    <div class="interpretation-box">
      <strong>Detection interpretation:</strong>
      ${
        isFake
          ? 'The result is classified as DEEPFAKE because one or more file-specific signals exceeded the decision threshold. Review the localized findings below to inspect dominant acoustic, visual, or temporal evidence.'
          : `The result is classified as GENUINE because analyzed file-specific signals remained consistent with natural ${
              isAudio ? 'speech' : 'media'
            } behavior.`
      }
    </div>

    ${
      shapItems.length > 0
        ? `
    <div class="section-header">2. Acoustic Feature Contributions (KernelSHAP)</div>
    <p style="font-size: 11px; color: #475569; margin-bottom: 10px;">
      Top acoustic feature attributions. Positive values push toward synthetic speech; negative values push toward organic speech.
    </p>
    <table class="shap-table">
      <thead>
        <tr>
          <th>Acoustic Descriptor</th>
          <th>Feature Domain</th>
          <th>SHAP Attribution</th>
          <th>Evidence Impact</th>
        </tr>
      </thead>
      <tbody>
        ${shapItems
          .map(
            (s) => `
          <tr>
            <td><code>${escapeHtml(s.feature)}</code></td>
            <td>${
              s.feature.includes('mfcc')
                ? 'Cepstral Formant Domain'
                : s.feature.includes('spectral')
                ? 'Frequency Spectrum'
                : 'Temporal Dynamics'
            }</td>
            <td style="font-weight: 700; color: ${s.value >= 0 ? '#b91c1c' : '#215e61'};">
              ${s.value >= 0 ? '+' : ''}${s.value.toFixed(4)}
            </td>
            <td>${s.value >= 0 ? 'Pushes toward Synthetic AI Vocoder' : 'Pushes toward Organic Human Vocal Tract'}</td>
          </tr>
        `,
          )
          .join('')}
      </tbody>
    </table>`
        : ''
    }

    <div class="section-header">${shapItems.length > 0 ? '3' : '2'}. Forensic Anomaly Breakdown &amp; Localization</div>
    <table class="reasons-table">
      <thead>
        <tr>
          <th style="width: 24%;">Forensic Category</th>
          <th style="width: 28%;">Anomaly Location / Domain</th>
          <th style="width: 38%;">Detailed Findings</th>
          <th style="width: 10%;">Risk</th>
        </tr>
      </thead>
      <tbody>
        ${reasons
          .map(
            (r, i) => `
          <tr>
            <td><strong>#${i + 1} ${escapeHtml(r.category)}</strong></td>
            <td><span class="location-badge">${escapeHtml(r.location)}</span></td>
            <td>${escapeHtml(r.description)}</td>
            <td>
              <span class="risk-badge ${
                r.severity === 'High' ? 'risk-high' : r.severity === 'Medium' ? 'risk-medium' : 'risk-normal'
              }">${escapeHtml(r.severity)}</span>
            </td>
          </tr>
        `,
          )
          .join('')}
      </tbody>
    </table>

    <div style="background: #f4f2f2; border: 1px solid #dedad9; padding: 12px; border-radius: 6px; font-size: 11px; color: #484f59; margin-top: 20px;">
      <strong>Report scope:</strong> This document records the result and file-specific evidence available at detection time. It is intended for automated triage alongside provenance and chain-of-custody verification.
    </div>

    <div class="footer-note">
      <span>Generated by DECEPTA Deepfake Detection Platform</span>
      <span>Verification ID: ${escapeHtml(analysis.id.slice(0, 12).toUpperCase())}</span>
    </div>
  </div>
</body>
</html>`
}

export const downloadForensicReport = (analysis: DetectionRecord) => {
  const htmlContent = generateReportHTML(analysis)
  const blob = new Blob([htmlContent], { type: 'text/html' })
  const url = URL.createObjectURL(blob)

  const printWindow = window.open(url, '_blank')
  if (printWindow) {
    printWindow.onload = () => {
      printWindow.focus()
      setTimeout(() => {
        printWindow.print()
      }, 250)
    }
  }

  const link = document.createElement('a')
  link.href = url
  link.download = `Decepta_Forensic_Report_${analysis.fileName.replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/\.[^/.]+$/, '')}_${analysis.id.slice(0, 8)}.html`
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)

  window.setTimeout(() => {
    URL.revokeObjectURL(url)
  }, 15000)
}
