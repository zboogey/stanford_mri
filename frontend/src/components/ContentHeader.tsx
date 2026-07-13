import { apiDocsUrl } from "../api/client";

export function ContentHeader() {
  return (
    <div className="content-header">
      <div className="content-header__brand">
        Brain MRI <span>AI</span>
      </div>
      <a className="content-header__docs" href={apiDocsUrl()} target="_blank" rel="noreferrer">
        API Docs ↗
      </a>
    </div>
  );
}
