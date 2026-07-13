import { Route, Routes } from "react-router-dom";
import { Sidebar } from "./components/Sidebar";
import { Downgrader } from "./pages/Downgrader";
import { FieldTranslation } from "./pages/FieldTranslation";
import { Home } from "./pages/Home";
import { TumorSegmentation } from "./pages/TumorSegmentation";

export default function App() {
  return (
    <div className="app">
      <Sidebar />
      <main className="app__content">
        <div className="app__content-inner">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/field-translation" element={<FieldTranslation />} />
            <Route path="/tumor-segmentation" element={<TumorSegmentation />} />
            <Route path="/downgrader" element={<Downgrader />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}
