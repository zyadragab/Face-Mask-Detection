import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#060A13',
          900: '#0A101C',
          850: '#0B1220',
          800: '#0F1829',
          700: '#16223A',
          600: '#1E2D4A',
        },
        line: {
          DEFAULT: 'rgba(148, 163, 184, 0.14)',
          strong: 'rgba(148, 163, 184, 0.26)',
        },
        fg: {
          DEFAULT: '#E6EDF7',
          muted: '#94A3B8',
          dim: '#7C8BA3',
        },
        // Class colors from the project specification. Never change these.
        mask: {
          ok: '#00C800',
          bad: '#E60000',
          warn: '#FF8C00',
        },
      },
      fontFamily: {
        sans: ['Inter', '"Segoe UI"', 'system-ui', '-apple-system', 'Roboto', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"Cascadia Mono"', 'Consolas', 'ui-monospace', 'monospace'],
      },
      keyframes: {
        scan: {
          '0%': { transform: 'translateY(-100%)', opacity: '0' },
          '12%': { opacity: '1' },
          '88%': { opacity: '1' },
          '100%': { transform: 'translateY(0)', opacity: '0' },
        },
      },
      animation: {
        scan: 'scan 3.8s ease-in-out infinite',
      },
    },
  },
  plugins: [],
} satisfies Config;
