import { useState, ChangeEvent } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file)); 
      setResultUrl(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setIsLoading(true);
    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      // Point to your FastAPI backend
      const response = await axios.post("http://127.0.0.1:8000/deblur", formData, {
        responseType: 'blob',
      });
      const imageUrl = URL.createObjectURL(response.data);
      setResultUrl(imageUrl);
    } catch (error) {
      console.error("Error:", error);
      alert("Backend error. Is FastAPI running on port 8000?");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: "800px", margin: "0 auto", padding: "2rem", textAlign: "center", fontFamily: "Arial" }}>
      <h1>ClearText <span style={{ fontSize: "0.5em", color: "#666" }}>AI Restoration</span></h1>
      
      <div style={{ margin: "2rem 0", padding: "2rem", border: "2px dashed #ccc", borderRadius: "12px" }}>
        <input type="file" accept="image/*" onChange={handleFileChange} />
        <p style={{marginTop: "10px", color: "#888"}}>Upload a blurry document (JPG/PNG)</p>
      </div>

      <button 
        onClick={handleUpload} 
        disabled={!selectedFile || isLoading}
        style={{ 
          padding: "12px 24px", fontSize: "1rem", 
          backgroundColor: isLoading ? "#ccc" : "#007bff",
          color: "white", border: "none", borderRadius: "6px", cursor: "pointer"
        }}
      >
        {isLoading ? "Restoring..." : "Restore Image ✨"}
      </button>

      <div style={{ display: "flex", justifyContent: "center", gap: "20px", marginTop: "3rem", flexWrap: "wrap" }}>
        {previewUrl && (
          <div>
            <h3>Original</h3>
            <img src={previewUrl} style={{ width: "300px", borderRadius: "8px", border: "1px solid #ddd" }} />
          </div>
        )}
        {resultUrl && (
          <div>
            <h3>Restored</h3>
            <img src={resultUrl} style={{ width: "300px", borderRadius: "8px", border: "2px solid #28a745", boxShadow: "0 0 15px rgba(40, 167, 69, 0.3)" }} />
          </div>
        )}
      </div>
    </div>
  );
}

export default App;