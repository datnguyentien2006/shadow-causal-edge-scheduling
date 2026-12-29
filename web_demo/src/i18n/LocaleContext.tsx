import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  translate,
  translateDynamic,
  type Locale as LocaleValue,
  type TranslationKey,
} from "./translations";

export type Locale = LocaleValue;

export interface LocaleContextValue {
  locale: Locale;
  setLocale: (l: Locale) => void;
  toggleLocale: () => void;
  t: (key: TranslationKey, params?: Record<string, string | number>) => string;
  td: (text: string, params?: Record<string, string | number>) => string;
}

const LocaleContext = createContext<LocaleContextValue | null>(null);

const STORAGE_KEY = "sce-locale";

function readInitialLocale(): Locale {
  try {
    if (typeof window === "undefined") {
      return "en";
    }
    const stored = window.localStorage.getItem(STORAGE_KEY);
    return stored === "vi" || stored === "en" ? stored : "en";
  } catch {
    return "en";
  }
}

export function LocaleProvider({ children }: { children: ReactNode }): ReactNode {
  const [locale, setLocaleState] = useState<Locale>(readInitialLocale);

  useEffect(() => {
    try {
      if (typeof window !== "undefined") {
        window.localStorage.setItem(STORAGE_KEY, locale);
      }
    } catch {
      // storage unavailable (privacy mode / quota): locale still applies in-memory
    }
    try {
      if (typeof document !== "undefined") {
        document.documentElement.lang = locale;
      }
    } catch {
      // document not ready: language attribute sync is best-effort
    }
  }, [locale]);

  const setLocale = useCallback((l: Locale): void => {
    setLocaleState(l);
  }, []);

  const toggleLocale = useCallback((): void => {
    setLocaleState((current) => (current === "en" ? "vi" : "en"));
  }, []);

  const t = useCallback(
    (key: TranslationKey, params?: Record<string, string | number>): string =>
      translate(locale, key, params),
    [locale],
  );

  const td = useCallback(
    (text: string, params?: Record<string, string | number>): string =>
      translateDynamic(locale, text, params),
    [locale],
  );

  const value = useMemo<LocaleContextValue>(
    () => ({ locale, setLocale, toggleLocale, t, td }),
    [locale, setLocale, toggleLocale, t, td],
  );

  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}

export function useLocale(): LocaleContextValue {
  const ctx = useContext(LocaleContext);
  if (ctx === null) {
    throw new Error("useLocale must be used within a LocaleProvider");
  }
  return ctx;
}
