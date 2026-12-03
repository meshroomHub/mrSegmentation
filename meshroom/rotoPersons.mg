{
    "header": {
        "releaseVersion": "2026.1.0+develop",
        "fileVersion": "2.1",
        "nodesVersions": {
            "CameraInit": "12.1",
            "CopyFiles": "1.3",
            "ViTMatte": "1.0",
            "VideoSegmentationSam3Boxes": "5.0",
            "VideoSegmentationSam3Text": "2.0"
        },
        "template": true,
        "templateInfo": {
            "category": "Segmentation",
            "icon": "content_cut"
        }
    },
    "graph": {
        "CameraInit_1": {
            "nodeType": "CameraInit",
            "position": [
                -200,
                0
            ],
            "inputs": {}
        },
        "CopyFiles_1": {
            "nodeType": "CopyFiles",
            "position": [
                600,
                0
            ],
            "inputs": {
                "inputFiles": [
                    "{ViTMatte_1.output}"
                ]
            }
        },
        "ViTMatte_1": {
            "nodeType": "ViTMatte",
            "position": [
                400,
                0
            ],
            "inputs": {
                "input": "{VideoSegmentationSam3Boxes_1.input}",
                "inputMask": "{VideoSegmentationSam3Boxes_1.output}",
                "kernelSize": 125
            }
        },
        "VideoSegmentationSam3Boxes_1": {
            "nodeType": "VideoSegmentationSam3Boxes",
            "position": [
                200,
                0
            ],
            "inputs": {
                "input": "{VideoSegmentationSam3Text_1.input}",
                "bboxesFolder": "{VideoSegmentationSam3Text_1.output}",
                "targetTileSize": 252
            }
        },
        "VideoSegmentationSam3Text_1": {
            "nodeType": "VideoSegmentationSam3Text",
            "position": [
                0,
                0
            ],
            "inputs": {
                "input": "{CameraInit_1.output}",
                "combineFwdAndBwdSeg": true,
                "timeSlicing": true,
                "sliceSize": 64,
                "outputCryptomatte": true
            }
        }
    }
}