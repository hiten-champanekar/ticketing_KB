# sync_sharepoint.py
import os
import json
from dotenv import load_dotenv
from office365.runtime.auth.user_credential import UserCredential
from office365.sharepoint.client_context import ClientContext
from office365.sharepoint.files.file import File

load_dotenv()

SITE_URL = os.getenv("SHAREPOINT_SITE_URL")
EMAIL = os.getenv("USER_EMAIL")
PASSWORD = os.getenv("USER_PASSWORD")

def sync():
    ctx = ClientContext(SITE_URL).with_credentials(UserCredential(EMAIL, PASSWORD))
    
    # 1. Transcripts library
    try:
        files = ctx.web.get_folder_by_server_relative_url("Transcripts").files
        ctx.load(files)
        ctx.execute_query()
        os.makedirs("data/raw_docs", exist_ok=True)
        for f in files:
            name = f.properties["Name"]
            if name.lower().endswith((".docx", ".pdf", ".jpg", ".png", ".txt")):
                local_path = f"data/raw_docs/{name}"
                with open(local_path, "wb") as local_file:
                    f.download(local_file).execute_query()
                print(f"Downloaded: {name}")
    except Exception as e:
        print("Transcripts sync failed:", e)

    # 2. KB Library (metadata-aware)
    try:
        kb_folder = ctx.web.get_folder_by_server_relative_url("KB Library")
        files = kb_folder.files
        ctx.load(files)
        ctx.execute_query()
        os.makedirs("data/metadata", exist_ok=True)
        for f in files:
            name = f.properties["Name"]
            if name.lower().endswith((".docx", ".pdf")):
                # Download file
                local_doc = f"data/raw_docs/{name}"
                with open(local_doc, "wb") as lf:
                    f.download(lf).execute_query()
                
                # Try to get list item metadata (if it's from form)
                try:
                    item = f.listItemAllFields
                    ctx.load(item)
                    ctx.execute_query()
                    fields = item.properties
                    meta = {
                        "Module": fields.get("Module", ""),
                        "Submodule": fields.get("Submodule", ""),
                        "Device": fields.get("Device_x0020_Model", ""),
                        "Firmware": fields.get("Firmware", ""),
                        "Error_Code": fields.get("Error_x0020_Code", ""),
                        "Symptom": fields.get("Symptom", ""),
                        "Root_Cause": fields.get("Root_x0020_Cause", ""),
                        "Resolution": fields.get("Resolution", ""),
                        "Validation": fields.get("Validation", ""),
                        "Status": fields.get("Status", "")
                    }
                    with open(f"data/metadata/{name}.json", "w", encoding="utf-8") as mf:
                        json.dump(meta, mf, indent=2, ensure_ascii=False)
                    print(f"Metadata saved for: {name}")
                except:
                    print(f"No metadata for: {name}")
    except Exception as e:
        print("KB Library sync failed:", e)

    print("\nSync finished. Run app.py")

if __name__ == "__main__":
    sync()