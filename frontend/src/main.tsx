import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import { BackendHealthProvider } from './hooks/useBackendHealth';
import './index.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <BackendHealthProvider>
        <App />
      </BackendHealthProvider>
    </BrowserRouter>
  </StrictMode>,
);
