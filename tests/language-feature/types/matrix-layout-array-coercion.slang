// Regression test: an array of matrices whose element type carries an explicit
// `row_major`/`column_major` layout converts to a plain array of the same
// matrix type (and back), when passed to a function parameter, assigned to a
// local, or copied from a struct field.
//
// The layout of a matrix decides how it is packed in memory, not the values it
// holds, so every converted view must agree element-wise with the direct view.
// Before the fix the compiler only converted layout differences between scalar
// matrix types, so `matrix<float,4,4,RowMajor>[N]` to `float4x4[N]` failed with
// E30019 even though both spellings denote the same values.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type -compute -entry computeMain
//TEST(compute, vulkan):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -compute -entry computeMain
//TEST(compute, cuda):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cuda -output-using-type -compute -entry computeMain
//TEST:SIMPLE(filecheck=SPV): -target spirv-asm -entry vertexMain -stage vertex

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
//TEST_INPUT:cbuffer(data=[1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64]):name=Skin
RWStructuredBuffer<int> outputBuffer;

// The report's repro shape: a cbuffer of row-major matrices passed to a plain
// array parameter, through a vertex entry point. Only compilation is checked
// here; the values are checked by `computeMain` below.
// Slang `row_major` maps to SPIR-V `ColMajor` (the convention is inverted),
// and a row-major float4x4 element gets a 16-byte matrix stride.
cbuffer Skin
{
    row_major float4x4 bones[4];
}

// SPV: OpMemberDecorate {{.*}} ColMajor
// SPV: OpMemberDecorate {{.*}} MatrixStride 16

float3 skin(float4x4 b[4], uint i, float3 p)
{
    return mul(float4(p, 1), b[i]).xyz;
}

[shader("vertex")]
float4 vertexMain(float3 p : POSITION, uint i : BLENDINDICES) : SV_Position
{
    return float4(skin(bones, i, p), 1);
}

// Plain (default-layout) parameters: passing `bones` converts
// matrix<float,4,4,RowMajor>[4] to float4x4[4], and `rig.pose` below converts
// the two-element spelling of the same thing.
float takePlain(float4x4 b[4], uint i, uint r, uint c)
{
    return b[i][r][c];
}

float takePlain2(float4x4 b[2], uint i, uint r, uint c)
{
    return b[i][r][c];
}

// Layout-carrying parameters spelled with modern syntax: passing a plain array
// converts float2x3[2] to the layout-carrying element type.
typealias RowMatrix23 = matrix<float, 2, 3, MatrixLayoutMode.RowMajor>;
float takeRow(RowMatrix23 m[2], uint i, uint r, uint c)
{
    return m[i][r][c];
}

// A sized array of layout-carrying matrices converts to an unsized parameter.
float takeUnsized(float4x4 b[], uint i, uint r, uint c)
{
    return b[i][r][c];
}

struct Rig
{
    row_major float4x4 pose[2];
};

// Nested arrays convert recursively: matrix<float,4,4,RowMajor>[1][2] to
// float4x4[1][2].
float takeNested(float4x4 m[1][2], uint i, uint j, uint r, uint c)
{
    return m[i][j][r][c];
}

float compare(float a, float b)
{
    return a == b ? 1 : 0;
}

[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    // Every form writes its own buffer slot so a regression localizes to one
    // form. The value checks compare the converted view of a value with its
    // direct view, so they hold whichever way the target packs matrix memory.

    // Cbuffer array passed to a plain array parameter.
    outputBuffer[0] = int(compare(takePlain(bones, 1, 2, 3), bones[1][2][3]));

    // Cbuffer array assigned to a plain local array.
    float4x4 localBones[4] = bones;
    outputBuffer[1] = int(compare(localBones[2][1][0], bones[2][1][0]));

    // Local traditional-syntax row_major array, initialized with literals and
    // then passed and assigned.
    row_major float4x4 rigPose[2];
    rigPose[0] = float4x4(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    rigPose[1] = float4x4(
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32);
    float4x4 plainPose[2] = rigPose;
    outputBuffer[2] = int(
        compare(plainPose[1][0][0], rigPose[1][0][0]) +
        compare(plainPose[0][3][3], rigPose[0][3][3]));

    // Struct field passed to a plain array parameter.
    Rig rig;
    rig.pose[0] = rigPose[0];
    rig.pose[1] = rigPose[1];
    outputBuffer[3] = int(compare(takePlain2(rig.pose, 0, 1, 2), rig.pose[0][1][2]));

    // Plain array passed to a layout-carrying parameter (modern syntax).
    float2x3 plain2x3[2];
    plain2x3[0] = float2x3(1, 2, 3, 4, 5, 6);
    plain2x3[1] = float2x3(7, 8, 9, 10, 11, 12);
    outputBuffer[4] = int(
        compare(takeRow(plain2x3, 1, 0, 2), plain2x3[1][0][2]) +
        compare(takeRow(plain2x3, 0, 1, 1), plain2x3[0][1][1]));

    // A sized array of layout-carrying matrices converts to an unsized
    // parameter.
    outputBuffer[5] = int(compare(takeUnsized(rigPose, 1, 3, 0), rigPose[1][3][0]));

    // Nested arrays convert recursively.
    row_major float4x4 nested[1][2];
    nested[0][0] = rigPose[0];
    nested[0][1] = rigPose[1];
    float4x4 plainNested[1][2] = nested;
    outputBuffer[6] = int(
        compare(takeNested(plainNested, 0, 1, 2, 1), nested[0][1][2][1]) +
        compare(plainNested[0][0][3][0], nested[0][0][3][0]));

    // An explicit column_major array converts the same way.
    column_major float4x4 columns[2];
    columns[0] = rigPose[0];
    columns[1] = rigPose[1];
    float4x4 plainColumns[2] = columns;
    outputBuffer[7] = int(compare(plainColumns[1][2][3], columns[1][2][3]));

    // A single element of an array is a scalar layout conversion, which
    // already worked; pinned to keep it working. The literal values also check
    // that conversion does not disturb element data.
    float4x4 element = rigPose[1];
    outputBuffer[8] = int(compare(element[0][0], rigPose[1][0][0]));

    // The values of an explicitly initialized array survive conversion
    // unchanged.
    outputBuffer[9] = int(plainPose[1][0][0]); // 17

    // CHECK: 1
    // CHECK: 1
    // CHECK: 2
    // CHECK: 1
    // CHECK: 2
    // CHECK: 1
    // CHECK: 2
    // CHECK: 1
    // CHECK: 1
    // CHECK: 17
}
