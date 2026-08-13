# -*- coding: utf-8 -*-

import cv2
import numpy as np
import uvicorn

from fastapi import FastAPI, UploadFile, File
from paddleocr import PaddleOCR



app = FastAPI(
    title="PaddleOCR Service",
    version="1.0"
)



PAD_SIZE = 150



ocr = PaddleOCR(

    lang="ch",

    device="gpu:0",

    use_doc_orientation_classify=False,

    use_doc_unwarping=False,

    use_textline_orientation=True,

    text_det_limit_side_len=1280,

    text_det_limit_type="max",

    text_det_box_thresh=0.3,

    text_det_unclip_ratio=2.0,

    text_rec_score_thresh=0.0
)




def preprocess_image(img):


    img = cv2.copyMakeBorder(

        img,

        PAD_SIZE,
        PAD_SIZE,
        PAD_SIZE,
        PAD_SIZE,

        cv2.BORDER_CONSTANT,

        value=(255,255,255)

    )


    return img





def parse_ocr_result(results):


    texts = []

    scores = []


    for result in results:


        data = result.json


        while "res" in data:

            data = data["res"]



        rec_texts = data.get(
            "rec_texts",
            []
        )


        rec_scores = data.get(
            "rec_scores",
            []
        )



        for text, score in zip(
            rec_texts,
            rec_scores
        ):


            texts.append(
                text
            )


            scores.append(
                round(float(score),4)
            )


    return texts, scores





def run_ocr(img):


    results = ocr.predict(
        img
    )


    return parse_ocr_result(
        results
    )





@app.get("/")
def health_check():

    return {

        "service":"ocr",

        "status":"running"

    }





@app.post("/ocr")
async def ocr_api(
        file: UploadFile = File(...)
):


    try:


        content = await file.read()



        img_array = np.frombuffer(

            content,

            dtype=np.uint8

        )



        img = cv2.imdecode(

            img_array,

            cv2.IMREAD_COLOR

        )



        if img is None:


            return {

                "success":False,

                "message":"invalid image"

            }




        img = preprocess_image(
            img
        )



        texts, scores = run_ocr(
            img
        )



        return {


            "success":True,


            "count":len(texts),


            "text":"\n".join(texts),


            "data":[

                {

                    "text":text,

                    "score":score

                }

                for text,score in zip(
                    texts,
                    scores
                )

            ]

        }



    except Exception as e:


        return {

            "success":False,

            "message":str(e)

        }





if __name__ == "__main__":


    uvicorn.run(

        app,

        host="0.0.0.0",

        port=8001

    )