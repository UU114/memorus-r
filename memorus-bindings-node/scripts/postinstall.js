const os = require('os');
const path = require('path');
const fs = require('fs');

const PLATFORM_MAP = {
  'linux-x64': {
    pkg: '@memorus-r/linux-x64-gnu',
    file: 'memorus-r.linux-x64-gnu.node',
  },
  'darwin-arm64': {
    pkg: '@memorus-r/darwin-arm64',
    file: 'memorus-r.darwin-arm64.node',
  },
  'win32-x64': {
    pkg: '@memorus-r/win32-x64-msvc',
    file: 'memorus-r.win32-x64-msvc.node',
  },
};

const platform = os.platform();
const arch = os.arch();
const key = `${platform}-${arch}`;
const entry = PLATFORM_MAP[key];

if (!entry) {
  console.warn(
    `[memorus-r] Unsupported platform: ${platform}-${arch}. ` +
    `Prebuilt binaries are available for: ${Object.keys(PLATFORM_MAP).join(', ')}. ` +
    `You may need to build from source with \`npm run build\`.`
  );
  process.exit(0);
}

// Verify that the platform package was installed successfully
try {
  const resolved = require.resolve(entry.pkg);
  if (!fs.existsSync(resolved)) {
    throw new Error('Binary file not found');
  }
} catch (_err) {
  console.warn(
    `[memorus-r] Failed to resolve platform package "${entry.pkg}". ` +
    `The native binary for ${platform}-${arch} may not have been installed correctly. ` +
    `Try reinstalling with \`npm install memorus-r\` or build from source with \`npm run build\`.`
  );
}
